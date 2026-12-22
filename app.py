import os
import joblib
import pandas as pd
import gradio as gr

# ==========================================
# 1. LOAD THE TRAINED MACHINE LEARNING MODEL
# ==========================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "student_performance_model.pkl"
)

model = joblib.load(MODEL_PATH)


# ==========================================
# 2. COURSE RECOMMENDATION DATABASE
# ==========================================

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


# ==========================================
# 3. PREDICTION AND RECOMMENDATION FUNCTION
# ==========================================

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

    # Prepare student information in the exact
    # feature format used during model training.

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

    # Predict student risk
    prediction = int(model.predict(student)[0])

    risk_probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(student)[0]
        classes = list(model.classes_)

        if 1 in classes:
            risk_probability = float(
                probabilities[classes.index(1)]
            ) * 100

    if prediction == 1:
        status = "⚠️ Potentially At Risk"
    else:
        status = "✅ Lower Predicted Risk"

    if risk_probability is not None:
        report = (
            f"STUDENT PERFORMANCE REPORT\n\n"
            f"Prediction: {status}\n"
            f"Estimated Risk Probability: "
            f"{risk_probability:.2f}%\n\n"
            f"Attendance: {attendance}%\n"
            f"Internal Marks: {internal_marks}\n"
            f"Assignment Marks: {assignment_marks}\n"
            f"Previous Grade: {previous_grade}\n"
            f"Study Hours per Week: {study_hours}\n"
            f"LMS Logins per Week: {lms_logins}\n"
            f"Backlogs: {backlogs}\n"
            f"Department: {department}\n"
            f"Learning Style: {learning_style}\n"
        )
    else:
        report = (
            f"STUDENT PERFORMANCE REPORT\n\n"
            f"Prediction: {status}\n"
            f"Attendance: {attendance}%\n"
            f"Department: {department}\n"
        )

    # ======================================
    # 4. PERSONALIZED COURSE RECOMMENDATIONS
    # ======================================

    topics = [
        topic.strip()
        for topic in weak_topics.split(",")
        if topic.strip()
    ]

    interest_list = [
        item.strip()
        for item in interests.split(",")
        if item.strip()
    ]

    completed = {
        item.strip().lower()
        for item in completed_courses.split(",")
        if item.strip()
    }

    recommendations = []

    # Recommend courses based on weak topics
    for topic in topics:
        matched = False

        for category, course_list in COURSES.items():
            if topic.lower() in category.lower():
                for course in course_list:
                    if course.lower() not in completed:
                        recommendations.append(
                            f"📘 {course} — Strengthen {topic}"
                        )
                        matched = True
                        break

        if not matched:
            recommendations.append(
                f"📘 Review fundamentals and practise exercises "
                f"for {topic}"
            )

    # Recommend courses based on interests
    for interest in interest_list:
        for category, course_list in COURSES.items():
            if interest.lower() in category.lower():
                for course in course_list:
                    if course.lower() not in completed:
                        recommendations.append(
                            f"🎯 {course} — Matches your interest"
                        )
                        break

    # Add learning-style guidance
    style_advice = {
        "Visual": "Use diagrams, videos, and visual tutorials.",
        "Practice": "Focus on coding exercises and practical projects.",
        "Reading": "Use textbooks, notes, and written tutorials."
    }

    advice = style_advice.get(
        learning_style,
        "Combine reading, practice, and visual learning."
    )

    # Remove duplicate recommendations
    recommendations = list(dict.fromkeys(recommendations))

    # Limit the list to five courses
    recommendations = recommendations[:5]

    if not recommendations:
        recommendations = [
            "Explore Python Programming Fundamentals",
            "Explore Data Science Fundamentals",
            "Explore Statistics for Data Science"
        ]

    course_output = (
        "PERSONALIZED COURSE RECOMMENDATIONS\n\n"
        + "\n".join(recommendations)
        + f"\n\nLEARNING ADVICE\n{advice}"
    )

    return report, course_output


# ==========================================
# 5. CREATE THE DASHBOARD
# ==========================================

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="Smart Student Performance System"
) as app:

    gr.Markdown(
        """
        # 🎓 Smart Student Performance Prediction

        ### Personalized Course Recommendation System

        Enter student academic information to receive a
        model-based risk prediction and course recommendations.

        **Educational demonstration:** Predictions depend on the
        quality of the training data and should not be used alone
        to make decisions about students.
        """
    )

    with gr.Row():

        with gr.Column():
            gr.Markdown("### 📊 Student Academic Details")

            attendance = gr.Slider(
                minimum=0,
                maximum=100,
                value=80,
                label="Attendance Percentage"
            )

            internal_marks = gr.Slider(
                minimum=0,
                maximum=100,
                value=65,
                label="Internal Marks"
            )

            assignment_marks = gr.Slider(
                minimum=0,
                maximum=100,
                value=70,
                label="Assignment Marks"
            )

            previous_grade = gr.Slider(
                minimum=0,
                maximum=100,
                value=65,
                label="Previous Grade"
            )

            study_hours = gr.Slider(
                minimum=0,
                maximum=24,
                value=5,
                label="Study Hours per Week"
            )

            lms_logins = gr.Slider(
                minimum=0,
                maximum=50,
                value=8,
                label="LMS Logins per Week"
            )

            backlogs = gr.Slider(
                minimum=0,
                maximum=20,
                value=0,
                step=1,
                label="Number of Backlogs"
            )

            department = gr.Dropdown(
                choices=["AI", "CSE", "ECE"],
                value="AI",
                label="Department"
            )

            learning_style = gr.Dropdown(
                choices=["Visual", "Practice", "Reading"],
                value="Practice",
                label="Preferred Learning Style"
            )

        with gr.Column():
            gr.Markdown("### 📚 Course Preferences")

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
                value="",
                label="Completed Courses to Exclude",
                placeholder="Python Programming Fundamentals"
            )

            predict_button = gr.Button(
                "Predict Performance & Recommend Courses",
                variant="primary"
            )

    gr.Markdown("### 📈 Prediction Results")

    prediction_output = gr.Textbox(
        label="Student Performance Report",
        lines=10
    )

    recommendation_output = gr.Textbox(
        label="Personalized Course Recommendations",
        lines=10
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
            recommendation_output
        ]
    )


# ==========================================
# 6. RUN THE APPLICATION
# ==========================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))

    app.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False
    )