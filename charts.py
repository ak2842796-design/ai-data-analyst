import pandas as pd
import plotly.express as px

TIME_WORDS = ("month", "year", "date", "day", "week", "quarter")


def make_chart(df: pd.DataFrame, title: str = ""):
    """Result table se chart banata hai. Chart na bane to None."""
    if df is None or df.empty or len(df) < 2 or df.shape[1] < 2:
        return None

    num_cols = df.select_dtypes("number").columns.tolist()
    if not num_cols:
        return None

    # x axis: pehle time-like column, warna pehla non-numeric column
    x = next((c for c in df.columns if any(w in c.lower() for w in TIME_WORDS)), None)
    if x is None:
        x = next((c for c in df.columns if c not in num_cols), None)
    if x is None:
        return None

    y_cols = [c for c in num_cols if c != x]
    if not y_cols:
        return None
    y = y_cols[-1]

    is_time = any(w in x.lower() for w in TIME_WORDS)
    plot_df = df.head(30)

    if is_time:
        fig = px.line(plot_df, x=x, y=y, markers=True, title=title)
    else:
        fig = px.bar(plot_df, x=x, y=y, title=title, text_auto=".3s")

    fig.update_layout(template="plotly_white", title_font_size=16)
    return fig