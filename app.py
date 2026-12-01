
import os
import sqlite3
from functools import wraps

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash
)
from werkzeug.security import generate_password_hash, check_password_hash

from ml_engine import predict_lead, rule_based_prediction

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "leads.db")

app = Flask(__name__)
app.secret_key = os.environ.get(
    "SECRET_KEY", "change-this-secret-key-before-deployment"
)


# ---------------- DATABASE ----------------

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'customer',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS leads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER NOT NULL,
            contact_name TEXT NOT NULL,
            email TEXT NOT NULL,
            phone TEXT,
            company TEXT,
            interest TEXT,
            budget REAL DEFAULT 0,
            timeline TEXT,
            engagement TEXT,
            notes TEXT,
            score REAL DEFAULT 0,
            category TEXT,
            confidence REAL DEFAULT 0,
            classification_source TEXT,
            actual_category TEXT,
            status TEXT DEFAULT 'New',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(customer_id) REFERENCES users(id)
        )
    """)

    # Existing databases: add missing columns safely.
    existing = {
        row["name"]
        for row in cur.execute("PRAGMA table_info(leads)").fetchall()
    }

    migrations = {
        "confidence": "REAL DEFAULT 0",
        "classification_source": "TEXT",
        "actual_category": "TEXT"
    }

    for column, data_type in migrations.items():
        if column not in existing:
            cur.execute(
                f"ALTER TABLE leads ADD COLUMN {column} {data_type}"
            )

    # Create default admin only if it does not exist.
    admin_email = os.environ.get("ADMIN_EMAIL", "admin@leadai.com")
    admin_password = os.environ.get("ADMIN_PASSWORD", "Admin@123")

    admin = cur.execute(
        "SELECT id FROM users WHERE email = ?",
        (admin_email,)
    ).fetchone()

    if admin is None:
        cur.execute("""
            INSERT INTO users (name, email, password, role)
            VALUES (?, ?, ?, 'admin')
        """, (
            "System Admin",
            admin_email,
            generate_password_hash(admin_password)
        ))

    conn.commit()
    conn.close()


# ---------------- AUTHENTICATION ----------------

def login_required(role=None):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if "user_id" not in session:
                flash("Please login first.", "error")
                return redirect(url_for("login"))

            if role and session.get("role") != role:
                flash("You are not authorized to access this page.", "error")
                return redirect(url_for("home"))

            return view(*args, **kwargs)
        return wrapped
    return decorator


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or len(password) < 8:
            flash("Enter all details. Password must be at least 8 characters.", "error")
            return redirect(url_for("register"))

        conn = get_db()

        try:
            conn.execute("""
                INSERT INTO users (name, email, password, role)
                VALUES (?, ?, ?, 'customer')
            """, (
                name,
                email,
                generate_password_hash(password)
            ))
            conn.commit()
            flash("Registration successful. Please login.", "success")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("This email is already registered.", "error")

        finally:
            conn.close()

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["name"] = user["name"]
            session["role"] = user["role"]

            if user["role"] == "admin":
                return redirect(url_for("admin"))

            return redirect(url_for("customer"))

        flash("Invalid email or password.", "error")

    return render_template("login.html")


@app.route("/logout", methods=["POST"])
@login_required()
def logout():
    session.clear()
    flash("You have logged out.", "success")
    return redirect(url_for("home"))


# ---------------- CUSTOMER DASHBOARD ----------------

@app.route("/customer")
@login_required("customer")
def customer():
    conn = get_db()

    leads = conn.execute("""
        SELECT * FROM leads
        WHERE customer_id = ?
        ORDER BY id DESC
    """, (session["user_id"],)).fetchall()

    total = len(leads)
    hot = sum(1 for lead in leads if lead["category"] == "Hot")
    warm = sum(1 for lead in leads if lead["category"] == "Warm")
    cold = sum(1 for lead in leads if lead["category"] == "Cold")

    conn.close()

    return render_template(
        "customer.html",
        leads=leads,
        total=total,
        hot=hot,
        warm=warm,
        cold=cold
    )


# ---------------- LEAD SUBMISSION ----------------

@app.route("/submit", methods=["GET", "POST"])
@login_required("customer")
def submit():
    if request.method == "POST":
        try:
            lead = {
                "contact_name": request.form.get("contact_name", "").strip(),
                "email": request.form.get("email", "").strip(),
                "phone": request.form.get("phone", "").strip(),
                "company": request.form.get("company", "").strip(),
                "interest": request.form.get("interest", "Other"),
                "budget": float(request.form.get("budget", 0)),
                "timeline": request.form.get("timeline", "Unknown"),
                "engagement": request.form.get("engagement", "Low"),
                "notes": request.form.get("notes", "").strip()
            }

            if not lead["contact_name"] or not lead["email"]:
                flash("Contact name and email are required.", "error")
                return redirect(url_for("submit"))

            if lead["budget"] < 0:
                flash("Budget cannot be negative.", "error")
                return redirect(url_for("submit"))

        except (ValueError, TypeError):
            flash("Please enter a valid budget.", "error")
            return redirect(url_for("submit"))

        category, confidence, source = predict_lead(lead)

        # A separate transparent priority score for dashboard display.
        _, score, _ = rule_based_prediction(lead)

        conn = get_db()
        conn.execute("""
            INSERT INTO leads (
                customer_id, contact_name, email, phone, company,
                interest, budget, timeline, engagement, notes,
                score, category, confidence, classification_source, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'New')
        """, (
            session["user_id"],
            lead["contact_name"],
            lead["email"],
            lead["phone"],
            lead["company"],
            lead["interest"],
            lead["budget"],
            lead["timeline"],
            lead["engagement"],
            lead["notes"],
            score,
            category,
            confidence,
            source
        ))

        conn.commit()
        conn.close()

        flash(
            f"Lead submitted. Predicted category: {category} ({source}).",
            "success"
        )
        return redirect(url_for("customer"))

    return render_template("submit.html")


# ---------------- ADMIN DASHBOARD ----------------

@app.route("/admin")
@login_required("admin")
def admin():
    conn = get_db()

    leads = conn.execute("""
        SELECT leads.*, users.name AS customer_name
        FROM leads
        JOIN users ON leads.customer_id = users.id
        ORDER BY leads.id DESC
    """).fetchall()

    total = conn.execute(
        "SELECT COUNT(*) AS count FROM leads"
    ).fetchone()["count"]

    hot = conn.execute(
        "SELECT COUNT(*) AS count FROM leads WHERE category='Hot'"
    ).fetchone()["count"]

    warm = conn.execute(
        "SELECT COUNT(*) AS count FROM leads WHERE category='Warm'"
    ).fetchone()["count"]

    cold = conn.execute(
        "SELECT COUNT(*) AS count FROM leads WHERE category='Cold'"
    ).fetchone()["count"]

    labelled = conn.execute("""
        SELECT COUNT(*) AS count FROM leads
        WHERE actual_category IN ('Hot', 'Warm', 'Cold')
    """).fetchone()["count"]

    conn.close()

    return render_template(
        "admin.html",
        leads=leads,
        total=total,
        hot=hot,
        warm=warm,
        cold=cold,
        labelled=labelled
    )


# ---------------- ADMIN: CONFIRM ACTUAL CATEGORY ----------------

@app.route("/admin/label/<int:lead_id>", methods=["POST"])
@login_required("admin")
def label_lead(lead_id):
    actual_category = request.form.get("actual_category")

    if actual_category not in ["Hot", "Warm", "Cold"]:
        flash("Invalid actual category.", "error")
        return redirect(url_for("admin"))

    conn = get_db()
    result = conn.execute("""
        UPDATE leads
        SET actual_category = ?
        WHERE id = ?
    """, (actual_category, lead_id))

    conn.commit()
    conn.close()

    if result.rowcount:
        flash("Actual category saved for model training.", "success")
    else:
        flash("Lead not found.", "error")

    return redirect(url_for("admin"))


# ---------------- ADMIN: UPDATE STATUS ----------------

@app.route("/admin/status/<int:lead_id>", methods=["POST"])
@login_required("admin")
def update_status(lead_id):
    status = request.form.get("status")

    allowed = ["New", "Contacted", "Qualified", "Converted", "Lost"]

    if status not in allowed:
        flash("Invalid status.", "error")
        return redirect(url_for("admin"))

    conn = get_db()
    conn.execute(
        "UPDATE leads SET status = ? WHERE id = ?",
        (status, lead_id)
    )
    conn.commit()
    conn.close()

    flash("Lead status updated.", "success")
    return redirect(url_for("admin"))


# ---------------- START APPLICATION ----------------

if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=True)
