#!/usr/bin/env python3
"""
Face Recognition Attendance System - Web Dashboard
Flask web application for viewing and managing attendance records.
"""

from flask import Flask, render_template, send_file, jsonify, request, redirect, url_for, flash
import csv
import os
from pathlib import Path
import datetime
from typing import List, Dict
import pandas as pd

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

class AttendanceManager:
    """Class to manage attendance data operations."""

    def __init__(self, attendance_file="attendance.csv"):
        self.attendance_file = attendance_file

    def get_attendance_data(self) -> List[Dict]:
        """
        Read attendance data from CSV file.

        Returns:
            List[Dict]: List of attendance records
        """
        if not Path(self.attendance_file).exists():
            return []

        try:
            with open(self.attendance_file, 'r') as f:
                reader = csv.DictReader(f)
                records = list(reader)
                # Sort by date and time (newest first)
                records.sort(key=lambda x: f"{x.get('Date', '')} {x.get('Time', '')}", reverse=True)
                return records
        except Exception as e:
            print(f"Error reading attendance file: {e}")
            return []

    def get_attendance_summary(self) -> Dict:
        """
        Generate attendance summary statistics.

        Returns:
            Dict: Summary statistics
        """
        records = self.get_attendance_data()

        if not records:
            return {
                "total_records": 0,
                "unique_people": 0,
                "today_count": 0,
                "this_week_count": 0
            }

        unique_people = set()
        today_count = 0
        this_week_count = 0

        today = datetime.date.today()
        week_start = today - datetime.timedelta(days=today.weekday())

        for record in records:
            name = record.get('Name', '')
            date_str = record.get('Date', '')

            unique_people.add(name)

            try:
                record_date = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
                if record_date == today:
                    today_count += 1
                if record_date >= week_start:
                    this_week_count += 1
            except ValueError:
                continue

        return {
            "total_records": len(records),
            "unique_people": len(unique_people),
            "today_count": today_count,
            "this_week_count": this_week_count
        }

    def get_daily_stats(self, days=7) -> List[Dict]:
        """
        Get daily attendance statistics for the last N days.

        Args:
            days (int): Number of days to include

        Returns:
            List[Dict]: Daily statistics
        """
        records = self.get_attendance_data()
        daily_stats = {}

        # Initialize last N days
        for i in range(days):
            date = datetime.date.today() - datetime.timedelta(days=i)
            daily_stats[date.strftime("%Y-%m-%d")] = {
                "date": date.strftime("%Y-%m-%d"),
                "day_name": date.strftime("%A"),
                "count": 0,
                "people": set()
            }

        # Count attendance per day
        for record in records:
            date_str = record.get('Date', '')
            name = record.get('Name', '')

            if date_str in daily_stats:
                daily_stats[date_str]["count"] += 1
                daily_stats[date_str]["people"].add(name)

        # Convert to list and add unique people count
        result = []
        for date_str in sorted(daily_stats.keys(), reverse=True):
            stats = daily_stats[date_str]
            stats["unique_people"] = len(stats["people"])
            stats.pop("people")  # Remove set as it's not JSON serializable
            result.append(stats)

        return result

# Initialize attendance manager
attendance_manager = AttendanceManager()

@app.route('/')
def index():
    """Main dashboard page."""
    attendance_data = attendance_manager.get_attendance_data()
    summary = attendance_manager.get_attendance_summary()
    daily_stats = attendance_manager.get_daily_stats()

    return render_template('index.html', 
                         attendance_data=attendance_data[:50],  # Show latest 50 records
                         summary=summary,
                         daily_stats=daily_stats)

@app.route('/api/attendance')
def api_attendance():
    """API endpoint to get attendance data as JSON."""
    try:
        data = attendance_manager.get_attendance_data()
        return jsonify({
            "success": True,
            "data": data,
            "count": len(data)
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/summary')
def api_summary():
    """API endpoint to get attendance summary."""
    try:
        summary = attendance_manager.get_attendance_summary()
        return jsonify({
            "success": True,
            "data": summary
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/daily-stats')
def api_daily_stats():
    """API endpoint to get daily statistics."""
    try:
        days = request.args.get('days', 7, type=int)
        daily_stats = attendance_manager.get_daily_stats(days)
        return jsonify({
            "success": True,
            "data": daily_stats
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/download')
def download_attendance():
    """Download attendance data as CSV file."""
    try:
        if Path(attendance_manager.attendance_file).exists():
            return send_file(attendance_manager.attendance_file, 
                           as_attachment=True, 
                           download_name=f"attendance_{datetime.date.today()}.csv")
        else:
            flash("No attendance data available to download.", "warning")
            return redirect(url_for('index'))
    except Exception as e:
        flash(f"Error downloading file: {e}", "error")
        return redirect(url_for('index'))

@app.route('/clear-today')
def clear_today():
    """Clear today's attendance records."""
    try:
        if not Path(attendance_manager.attendance_file).exists():
            flash("No attendance data to clear.", "info")
            return redirect(url_for('index'))

        today = datetime.date.today().strftime("%Y-%m-%d")
        records = attendance_manager.get_attendance_data()

        # Filter out today's records
        filtered_records = [r for r in records if r.get('Date') != today]

        # Write back filtered records
        with open(attendance_manager.attendance_file, 'w', newline='') as f:
            if filtered_records:
                writer = csv.DictWriter(f, fieldnames=filtered_records[0].keys())
                writer.writeheader()
                writer.writerows(filtered_records)
            else:
                # Write empty file with headers
                writer = csv.writer(f)
                writer.writerow(["Name", "Date", "Time", "Status"])

        flash(f"Cleared {len(records) - len(filtered_records)} records from today.", "success")

    except Exception as e:
        flash(f"Error clearing today's records: {e}", "error")

    return redirect(url_for('index'))

@app.route('/system-info')
def system_info():
    """Display system information and known faces."""
    try:
        known_faces_dir = Path("known_faces")
        known_faces = []

        if known_faces_dir.exists():
            for person_dir in known_faces_dir.iterdir():
                if person_dir.is_dir():
                    image_count = len(list(person_dir.glob("*.jpg")))
                    known_faces.append({
                        "name": person_dir.name.replace("_", " ").title(),
                        "image_count": image_count,
                        "directory": person_dir.name
                    })

        system_info = {
            "known_faces": known_faces,
            "total_known_people": len(known_faces),
            "attendance_file_exists": Path(attendance_manager.attendance_file).exists(),
            "encodings_cached": Path("known_face_encodings.pkl").exists()
        }

        return render_template('system_info.html', system_info=system_info)

    except Exception as e:
        flash(f"Error loading system info: {e}", "error")
        return redirect(url_for('index'))

if __name__ == '__main__':
    print("Starting Face Recognition Attendance Web Dashboard...")
    print("Access the dashboard at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")

    app.run(host='0.0.0.0', port=5000, debug=True)
