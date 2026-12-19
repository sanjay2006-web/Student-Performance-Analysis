import plotly.express as px
import plotly.graph_objects as go


def grade_distribution(df, subject):
    fig = px.histogram(
        df,
        x="G3",
        nbins=20,
        title=f"{subject.title()} Final Grade Distribution",
        labels={"G3": "Final Grade"}
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Final Grade",
        yaxis_title="Number of Students"
    )

    return fig


def studytime_analysis(df):
    if "studytime" not in df.columns:
        return None

    summary = (
        df.groupby("studytime", as_index=False)["G3"]
        .mean()
    )

    fig = px.bar(
        summary,
        x="studytime",
        y="G3",
        title="Average Final Grade by Weekly Study Time",
        labels={
            "studytime": "Study Time Category",
            "G3": "Average Final Grade"
        }
    )

    fig.update_layout(template="plotly_dark")

    return fig


def absence_analysis(df):
    if "absences" not in df.columns:
        return None

    fig = px.scatter(
        df,
        x="absences",
        y="G3",
        color="sex" if "sex" in df.columns else None,
        title="Absences vs Final Grade",
        labels={
            "absences": "Number of Absences",
            "G3": "Final Grade"
        }
    )

    fig.update_layout(template="plotly_dark")

    return fig


def correlation_heatmap(df):
    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        return None

    corr = numeric_df.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Student Feature Correlation",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1
    )

    fig.update_layout(template="plotly_dark")

    return fig


def actual_vs_predicted(predictions):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=predictions["actual_G3"],
            y=predictions["predicted_G3"],
            mode="markers",
            name="Predictions"
        )
    )

    minimum = min(
        predictions["actual_G3"].min(),
        predictions["predicted_G3"].min()
    )

    maximum = max(
        predictions["actual_G3"].max(),
        predictions["predicted_G3"].max()
    )

    fig.add_trace(
        go.Scatter(
            x=[minimum, maximum],
            y=[minimum, maximum],
            mode="lines",
            name="Perfect Prediction"
        )
    )

    fig.update_layout(
        title="Actual vs Predicted Grades",
        xaxis_title="Actual G3",
        yaxis_title="Predicted G3",
        template="plotly_dark"
    )

    return fig
