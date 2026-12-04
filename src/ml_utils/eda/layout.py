from __future__ import annotations

import html
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

DEFAULT_COLORS: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


def render_html(obj: Any) -> str:
    """Convert a DataFrame, Styler, Plotly figure, layout block, or string to HTML."""
    if isinstance(obj, pd.DataFrame):
        return str(obj.to_html())
    if hasattr(obj, "set_table_attributes") and hasattr(obj, "to_html"):
        return f"<div style='display:inline-block'>{obj.to_html()}</div>"
    if hasattr(obj, "to_html") and callable(obj.to_html):
        # Supports Plotly figures and our own layout blocks.
        try:
            return str(obj.to_html(full_html=False, include_plotlyjs="cdn"))
        except TypeError:
            return str(obj.to_html())
    if hasattr(obj, "_repr_html_") and callable(obj._repr_html_):
        return str(obj._repr_html_())
    return str(obj)


class Grid:
    """Pure HTML/CSS grid layout container for notebook reports."""

    def __init__(
        self,
        contents: Sequence[Any],
        cols: int = 2,
        gap_px: int = 24,
        align_items: str = "start",
    ) -> None:
        if cols < 1:
            raise ValueError(f"cols must be >= 1, got {cols}.")
        self.contents = list(contents)
        self.cols = cols
        self.gap_px = gap_px
        self.align_items = align_items

    def to_html(self) -> str:
        """Render the grid and all child items as a self-contained HTML snippet."""
        cells = "".join(
            f"<div class='ml-utils-grid-cell'>{render_html(item)}</div>"
            for item in self.contents
        )
        style = (
            f"display:grid;"
            f"grid-template-columns:repeat({self.cols}, minmax(0, auto));"
            f"gap:{self.gap_px}px;"
            f"align-items:{self.align_items};"
        )
        return f"<div class='ml-utils-grid' style='{style}'>{cells}</div>"

    def _repr_html_(self) -> str:
        return self.to_html()


class HStack(Grid):
    """Horizontal flex/grid stack placing all items side by side in a single row."""

    def __init__(
        self,
        contents: Sequence[Any],
        margin: int = 50,
        align_items: str = "center",
    ) -> None:
        items = list(contents)
        super().__init__(
            items,
            cols=max(1, len(items)),
            gap_px=margin,
            align_items=align_items,
        )


class VStack(Grid):
    """Vertical stack placing each item on its own row."""

    def __init__(
        self,
        contents: Sequence[Any],
        gap_px: int = 24,
        align_items: str = "stretch",
    ) -> None:
        super().__init__(contents, cols=1, gap_px=gap_px, align_items=align_items)


def _display_html(markup: str) -> None:
    from IPython.display import HTML, display

    display(HTML(markup))


def display_hstack(
    items: Iterable[Any], margin: int = 75, show: bool = False
) -> HStack:
    """Create an ``HStack`` from ``items`` and optionally display it in a notebook."""
    stack = HStack(list(items), margin=margin)
    if show:
        _display_html(stack.to_html())
    return stack


def display_df_with_title(df: pd.DataFrame, title: str, show: bool = True) -> str:
    """Render a DataFrame with a bold title; optionally display it in a notebook."""
    table_html = df.style.set_table_attributes("style='font-size:100%'").to_html()
    markup = f"<b>{html.escape(title)}</b>{table_html}"
    if show:
        _display_html(markup)
    return markup


def tables_side_by_side(
    dfs: Mapping[str, pd.DataFrame],
    name: str = "",
    colors: Sequence[str] = DEFAULT_COLORS,
    precision: int = 2,
    with_grad: bool | int = False,
    show: bool = True,
) -> str:
    """Render multiple named DataFrames side by side as an HTML snippet."""
    if not colors:
        raise ValueError("colors must be a non-empty sequence.")
    p = max(0, int(precision))
    rendered_tables: list[str] = []

    for idx, (caption, df) in enumerate(dfs.items()):
        color = colors[idx % len(colors)]
        styles = [
            {
                "selector": "caption",
                "props": [
                    ("text-align", "center"),
                    ("font-size", "120%"),
                    ("color", color),
                ],
            }
        ]
        styler = (
            df.round(p)
            .style.set_table_attributes("style='display:inline-block;font-size:100%;'")
            .set_caption(caption)
            .set_table_styles(styles)
        )
        if with_grad:
            styler = (
                styler.background_gradient(axis=1)
                if with_grad == 2
                else styler.background_gradient()
            )
        rendered_tables.append(styler.to_html())

    heading = f"<h3>{html.escape(name)}</h3>" if name else ""
    body = HStack(rendered_tables, margin=24, align_items="start").to_html()
    markup = f"{heading}{body}"
    if show:
        _display_html(markup)
    return markup
