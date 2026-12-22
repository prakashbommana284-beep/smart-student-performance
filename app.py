```python
import os
import html
import joblib
import pandas as pd
import gradio as gr
import plotly.graph_objects as go

# =========================================
# LOAD EXISTING TRAINED MODEL
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "student_performance_model.pkl")

model = joblib.load(MODEL_PATH)

# =========================================
# COURSE DATABASE
# =========================================

COURSES = {
    "Programming": [
        "Python Programming Fundamentals",
        "Data Structures and Algorithms",
        "Object-Oriented Programming"
    ],
    "Statistics": [
        "Statistics for Data Science",
        "Probability Fundamentals",
        "Statistical Data Analysis"
    ],
    "AI": [
        "Introduction to Artificial Intelligence",
        "Machine Learning Fundamentals",
        "Deep Learning Basics"
    ],
    "Data Science": [
        "Data Analysis with Python",
        "Data Visualization",
        "Introduction to Data Science"
    ],
    "Mathematics": [
        "Linear Algebra Fundamentals",
        "Applied Mathematics",
        "Mathematics for Machine Learning"
    ],
    "Web Development": [
        "HTML and CSS Fundamentals",
        "JavaScript for Beginners",
        "Full-Stack Web Development"
    ],
    "Database": [
        "SQL Fundamentals",
        "Database Management Systems",
        "MongoDB for Beginners"
    ]
}

# =========================================
# GLOBAL STYLE
# =========================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.gradio-container {
    font-family: 'Inter', sans-serif !important;
    background: #f4f7fb !important;
    max-width: 1500px !important;
}

footer {display:none !important;}

#hero {
    background: linear-gradient(120deg, #111c40, #2448a5, #7048c9);
    padding: 30px;
    border-radius: 22px;
    color: white;
    margin-bottom: 20px;
}

#hero h1 {color:white !important; font-size:32px !important;}
#hero p {color:#e1eaff !important;}

.section-title {
    font-size: 22px;
    font-weight: 800;
    color: #172342;
    margin: 12px 0;
}

.metric {
    background: white;
    border: 1px solid #e5eaf3;
    padding: 22px;
    border-radius: 18px;
    min-height: 100px;
    box-shadow: 0 5px 20px rgba(20,40,90,.04);
}

.metric-label {
    color: #6b7790;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #182548;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #78849a;
    font-size: 12px;
    margin-top: 5px;
}

.panel {
    background: white;
    border: 1px solid #e5eaf3;
    border-radius: 18px;
    padding: 20px;
}

.course-card {
    background: white;
    border: 1px solid #e3e9f4;
    border-radius: 16px;
    padding: 17px;
    margin: 10px 0;
    border-left: 5px solid #5865e8;
}

.course-title {
    color: #192548;
    font-weight: 750;
    font-size: 16px;
}

.course-description {
    color: #68758e;
    font-size: 13px;
    margin-top: 7px;
}

.status-box {
    padding: 18px;
    border-radius: 15px;
    background: #eef4ff;
    border: 1px solid #d9e5ff;
    color: #1e3a8a;
    margin-bottom: 12px;
}

.disclaimer {
    color: #6b7790;
    background: #eef2f8;
    padding: 14px;
    border-radius: 12px;
    font-size: 12px;
}
"""

# =========================================
# HELPERS
# =========================================

def metric(label, value, note):
    return f"""
    <div class="metric">
        <div class="metric-label">{html.escape(str(label))}</div>
        <div class="metric-value">{html.escape(str(value))}</div>
        <div class="metric-note">{html.escape(str(note))}</div>
    </div>
    """

def course_cards(recommendations, advice):
    if not recommendations:
        recommendations = [
            ("Explore Python Programming Fundamentals",
             "Start with basic programming concepts.")
        ]

    result = ""

    for index, (name, reason) in enumerate(recommendations, start=1):
        result += f"""
        <div class="course-card">
            <div class="course-title">
                {index:02d} &nbsp; {html.escape(name)}
            </div>
            <div class="course-description">
                {html.escape(reason)}
            </div>
        </div>
        """

    result += f"""
    <div class="status-box">
        <b>Recommended learning approach</b><br>
        {html.escape(advice)}
    </div>
    """

    return result

def make_performance_chart(attendance, internal, assignment, previous):
    labels = [
        "Attendance",
        "Internal marks",
        "Assignment marks",
        "Previous grade"
    ]
    values = [attendance, internal, assignment, previous]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            text=[f"{v:.0f}%" for v in values],
            textposition="outside",
            marker=dict(
                color=["#4263eb", "#845ef7", "#20a779", "#f59f00"]
            ),
            hovertemplate="%{x}: %{y:.1f}<extra></extra>"
        )
    )

    fig.update_layout(
        height=330,
        margin=dict(l=15, r=15, t=30, b=25),
        yaxis=dict(range=[0, 115], title="Score / percentage"),
        xaxis_title="",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="Inter", color="#34415c"),
        showlegend=False
    )
    return fig

# =========================================
# PREDICTION ENGINE
# =========================================

def predict_student(
    attendance,
    internal_marks,
    assignment_marks,
    previous_grade,
    study_hours,
    lms_logins,
    backlogs,
    department,
    learning_style,
    weak_topics,
    interests,
    completed_courses
):
    student = pd.DataFrame([{
        "attendance": attendance,
        "internal_marks": internal_marks,
        "assignment_marks": assignment_marks,
        "previous_grade": previous_grade,
        "study_hours": study_hours,
        "lms_logins": lms_logins,
        "backlogs": backlogs,
        "department": department,
        "learning_style": learning_style
    }])

    prediction = int(model.predict(student)[0])

    risk_probability = None

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(student)[0]
            classes = list(model.classes_)
            if 1 in classes:
                risk_probability = float(
                    probabilities[classes.index(1)]
                ) * 100
        except (AttributeError, ValueError, TypeError):
            pass

    if prediction == 1:
        status = "Potentially At Risk"
        color = "#b42318"
        action = (
            "Consider supportive academic check-ins, "
            "review of difficult topics, and access to tutoring."
        )
    else:
        status = "Lower Predicted Risk"
        color = "#087443"
        action = (
            "Continue monitoring progress and reinforce "
            "effective learning habits."
        )

    probability_line = (
        f"<b>Model-estimated risk probability:</b> "
        f"{risk_probability:.1f}%<br>"
        if risk_probability is not None else
        "<b>Risk probability:</b> Not available from this model.<br>"
    )

    report = f"""
    <div class="panel">
        <h2 style="color:#192548;">Student Performance Report</h2>
        <div style="font-size:23px;font-weight:800;color:{color};">
            {html.escape(status)}
        </div>
        <br>
        {probability_line}
        <b>Department:</b> {html.escape(str(department))}<br>
        <b>Attendance:</b> {attendance:.0f}%<br>
        <b>Internal marks:</b> {internal_marks:.0f}/100<br>
        <b>Assignment marks:</b> {assignment_marks:.0f}/100<br>
        <b>Previous grade:</b> {previous_grade:.0f}/100<br>
        <b>Study hours per week:</b> {study_hours:.0f}<br>
        <b>LMS logins per week:</b> {lms_logins:.0f}<br>
        <b>Backlogs:</b> {backlogs}<br>
        <br>
        <div class="status-box">
            <b>Suggested next step</b><br>{html.escape(action)}
        </div>
        <div class="disclaimer">
            This is a model-based estimate, not a definitive assessment
            of a student's ability. Use it alongside human review.
        </div>
    </div>
    """

    # Course recommendations
    topics = [
        x.strip() for x in (weak_topics or "").split(",") if x.strip()
    ]
    interest_list = [
        x.strip() for x in (interests or "").split(",") if x.strip()
    ]
    completed = {
        x.strip().lower()
        for x in (completed_courses or "").split(",")
        if x.strip()
    }

    recommendations = []
    used_courses = set()

    def add_course(course, reason):
        key = course.lower()
        if key not in completed and key not in used_courses:
            recommendations.append((course, reason))
            used_courses.add(key)

    for topic in topics:
        matched = False
        for category, course_list in COURSES.items():
            if topic.lower() in category.lower() or category.lower() in topic.lower():
                for course in course_list:
                    before = len(recommendations)
                    add_course(course, f"Build your understanding of {topic}.")
                    if len(recommendations) > before:
                        matched = True
                        break
                if matched:
                    break

        if not matched:
            add_course(
                f"{topic} — Fundamentals and Practice",
                f"Review key concepts and solve exercises related to {topic}."
            )

    for interest in interest_list:
        for category, course_list in COURSES.items():
            if interest.lower() in category.lower() or category.lower() in interest.lower():
                for course in course_list:
                    add_course(course, f"Explore your interest in {interest}.")
                    break

    if not recommendations:
        for course in COURSES["Programming"]:
            add_course(course, "A foundational course to explore.")
            if len(recommendations) >= 5:
                break

    recommendations = recommendations[:5]

    advice = {
        "Visual": "Use diagrams, videos, mind maps, and visual tutorials.",
        "Practice": "Build small projects and solve practical exercises.",
        "Reading": "Use textbooks, structured notes, and written tutorials."
    }.get(learning_style, "Combine reading, practice, and visual learning.")

    cards = course_cards(recommendations, advice)
    chart = make_performance_chart(
        attendance, internal_marks, assignment_marks, previous_grade
    )

    csv_data = student.copy()
    csv_data["predicted_risk_class"] = prediction
    if risk_probability is not None:
        csv_data["estimated_risk_probability_percent"] = round(
            risk_probability, 2
        )

    csv_path = os.path.join(BASE_DIR, "latest_student_report.csv")
    csv_data.to_csv(csv_path, index=False)

    return report, cards, chart, csv_path

# =========================================
# DASHBOARD UI
# =========================================

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="violet",
        neutral_hue="slate"
    ),
    css=CSS,
    title="Student Intelligence | AI Analytics"
) as app:

    gr.HTML("""
    <div id="hero">
        <div style="font-size:13px;font-weight:700;letter-spacing:2px;">
            STUDENT INTELLIGENCE PLATFORM
        </div>
        <h1>🎓 Smart Student Analytics</h1>
        <p>
            AI-powered performance insights and personalized learning pathways.
        </p>
        <div style="font-size:12px;color:#dce5ff;">
            PERFORMANCE ANALYTICS &nbsp; • &nbsp; RISK ESTIMATION
            &nbsp; • &nbsp; COURSE DISCOVERY
        </div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1, min_width=190):
            gr.Markdown("## 🧭 Navigation")
            page = gr.Radio(
                choices=[
                    "Overview",
                    "AI Prediction Center",
                    "Course Recommendations"
                ],
                value="Overview",
                label="Go to"
            )
            gr.Markdown("""
            <div class="panel">
            <b>About this project</b><br><br>
            A machine-learning demonstration that estimates academic
            risk and suggests learning resources.
            <br><br>
            <span style="color:#64748b;font-size:12px;">
            Built with Python, scikit-learn, Gradio and Plotly.
            </span>
            </div>
            """)

        with gr.Column(scale=5, min_width=300):

            with gr.Column(visible=True) as overview_page:
                gr.HTML('<div class="section-title">Overview</div>')

                with gr.Row():
                    gr.HTML(metric("AI ENGINE", "READY", "Model loaded"))
                    gr.HTML(metric("INPUT FEATURES", "09", "Academic indicators"))
                    gr.HTML(metric("COURSE CATALOG", "07", "Learning categories"))
                    gr.HTML(metric("RECOMMENDATIONS", "Up to 5", "Per analysis"))

                gr.Markdown("### Understand the student profile")

                with gr.Row():
                    with gr.Column():
                        ov_attendance = gr.Slider(
                            0, 100, value=80, label="Attendance (%)"
                        )
                        ov_internal = gr.Slider(
                            0, 100, value=65, label="Internal marks"
                        )
                    with gr.Column():
                        ov_assignment = gr.Slider(
                            0, 100, value=70, label="Assignment marks"
                        )
                        ov_previous = gr.Slider(
                            0, 100, value=65, label="Previous grade"
                        )

                overview_chart = gr.Plot(
                    label="Academic Indicator Comparison",
                    value=make_performance_chart(80, 65, 70, 65)
                )

                gr.Markdown("""
                <div class="disclaimer">
                The overview uses editable example values. It does not
                represent a live count of students or historical institutional data.
                </div>
                """)

            with gr.Column(visible=False) as prediction_page:
                gr.HTML('<div class="section-title">AI Prediction Center</div>')
                gr.Markdown(
                    "Enter academic details to run your existing trained model."
                )

                with gr.Row():
                    with gr.Column():
                        attendance = gr.Slider(
                            0, 100, value=80, label="Attendance Percentage"
                        )
                        internal_marks = gr.Slider(
                            0, 100, value=65, label="Internal Marks"
                        )
                        assignment_marks = gr.Slider(
                            0, 100, value=70, label="Assignment Marks"
                        )
                        previous_grade = gr.Slider(
                            0, 100, value=65, label="Previous Grade"
                        )
                        study_hours = gr.Slider(
                            0, 24, value=5, label="Study Hours per Week"
                        )
                    with gr.Column():
                        lms_logins = gr.Slider(
                            0, 50, value=8, label="LMS Logins per Week"
                        )
                        backlogs = gr.Slider(
                            0, 20, value=0, step=1, label="Number of Backlogs"
                        )
                        department = gr.Dropdown(
                            ["AI", "CSE", "ECE"], value="AI", label="Department"
                        )
                        learning_style = gr.Dropdown(
                            ["Visual", "Practice", "Reading"],
                            value="Practice", label="Preferred Learning Style"
                        )

                gr.HTML('<div class="section-title">Learning Preferences</div>')

                weak_topics = gr.Textbox(
                    value="Programming, Statistics",
                    label="Weak Topics",
                    placeholder="Programming, Statistics"
                )
                interests = gr.Textbox(
                    value="AI, Data Science",
                    label="Interests",
                    placeholder="AI, Data Science"
                )
                completed_courses = gr.Textbox(
                    label="Completed Courses to Exclude",
                    placeholder="Python Programming Fundamentals"
                )

                predict_button = gr.Button(
                    "✨ Analyze Student & Generate Learning Plan",
                    variant="primary",
                    size="lg"
                )

                prediction_output = gr.HTML()
                chart_output = gr.Plot(label="Academic Indicator Comparison")
                report_file = gr.File(label="Download Student Report (CSV)")

            with gr.Column(visible=False) as courses_page:
                gr.HTML('<div class="section-title">Personalized Learning Hub</div>')
                gr.Markdown("""
                Enter a student's interests and weak topics in the AI Prediction
                Center. Run the analysis to generate personalized course cards.
                """)
                recommendation_output = gr.HTML(
                    '<div class="panel">Your personalized recommendations will appear here after analysis.</div>'
                )

            def change_page(selected):
                return (
                    gr.update(visible=selected == "Overview"),
                    gr.update(visible=selected == "AI Prediction Center"),
                    gr.update(visible=selected == "Course Recommendations")
                )

            page.change(
                fn=change_page,
                inputs=page,
                outputs=[overview_page, prediction_page, courses_page]
            )

            def update_overview_chart(a, i, s, p):
                return make_performance_chart(a, i, s, p)

            for control in [ov_attendance, ov_internal, ov_assignment, ov_previous]:
                control.change(
                    fn=update_overview_chart,
                    inputs=[ov_attendance, ov_internal, ov_assignment, ov_previous],
                    outputs=overview_chart
                )

            predict_button.click(
                fn=predict_student,
                inputs=[
                    attendance,
                    internal_marks,
                    assignment_marks,
                    previous_grade,
                    study_hours,
                    lms_logins,
                    backlogs,
                    department,
                    learning_style,
                    weak_topics,
                    interests,
                    completed_courses
                ],
                outputs=[
                    prediction_output,
                    recommendation_output,
                    chart_output,
                    report_file
                ]
            )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    app.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False
    )
```
