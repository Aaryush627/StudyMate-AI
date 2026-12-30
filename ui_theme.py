"""Session-driven dark and light styling for the StudyMate Streamlit UI."""

from string import Template

import streamlit as st


THEMES = {
    "dark": {
        "color_scheme": "dark",
        "background": "#0B1020",
        "main_surface": "#111A2E",
        "surface": "#151F34",
        "surface_hover": "#1B2942",
        "sidebar": "#0D1425",
        "text": "#E8EDF7",
        "muted": "#A4B0C4",
        "border": "#29364E",
        "accent": "#625FE2",
        "accent_hover": "#7471F0",
        "accent_soft": "#25284D",
        "focus": "#52D4D0",
        "shadow": "rgba(0, 0, 0, 0.22)",
    },
    "light": {
        "color_scheme": "light",
        "background": "#F4F6FB",
        "main_surface": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_hover": "#F0F2FA",
        "sidebar": "#FFFFFF",
        "text": "#20263A",
        "muted": "#667085",
        "border": "#E0E5EF",
        "accent": "#514BC8",
        "accent_hover": "#423CAF",
        "accent_soft": "#EFEEFF",
        "focus": "#007C85",
        "shadow": "rgba(28, 38, 68, 0.06)",
    },
}


THEME_CSS = Template(
    """<style>
:root {
    color-scheme: $color_scheme;
    --sm-background: $background;
    --sm-main-surface: $main_surface;
    --sm-surface: $surface;
    --sm-surface-hover: $surface_hover;
    --sm-sidebar: $sidebar;
    --sm-text: $text;
    --sm-muted: $muted;
    --sm-border: $border;
    --sm-accent: $accent;
    --sm-accent-hover: $accent_hover;
    --sm-accent-soft: $accent_soft;
    --sm-focus: $focus;
    --sm-shadow: $shadow;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--sm-background) !important;
    color: var(--sm-text) !important;
}

[data-testid="stMain"] {
    background: var(--sm-background) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background: var(--sm-sidebar) !important;
    border-color: var(--sm-border) !important;
}

.stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp label, .stApp li, .stApp [data-testid="stMarkdownContainer"] {
    color: var(--sm-text);
}

.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp small {
    color: var(--sm-muted);
}

[data-testid="stVerticalBlockBorderWrapper"] > div {
    background: var(--sm-surface) !important;
    border-color: var(--sm-border) !important;
    box-shadow: 0 8px 24px var(--sm-shadow);
}

[data-testid="stChatMessage"] {
    background: var(--sm-surface) !important;
    border: 1px solid var(--sm-border);
    border-radius: 14px;
    padding: 1rem;
    margin-block: 0.5rem;
}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    background: var(--sm-main-surface) !important;
    color: var(--sm-text) !important;
    border-color: var(--sm-border) !important;
}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: var(--sm-muted) !important;
    opacity: 0.8;
}

[data-baseweb="popover"] > div,
[role="listbox"],
[role="option"] {
    background: var(--sm-surface) !important;
    color: var(--sm-text) !important;
}

[data-testid="stFileUploader"] section {
    background: var(--sm-surface) !important;
    border: 1px dashed var(--sm-border) !important;
    border-radius: 12px;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--sm-accent) !important;
    background: var(--sm-surface-hover) !important;
}

[data-testid="stFileUploader"] button,
[data-testid="stDownloadButton"] button,
[data-testid="stButton"] button {
    background: var(--sm-main-surface) !important;
    color: var(--sm-text) !important;
    border-color: var(--sm-border) !important;
    transition: background-color 140ms ease, border-color 140ms ease, transform 140ms ease;
}

[data-testid="stButton"] button:hover,
[data-testid="stDownloadButton"] button:hover {
    border-color: var(--sm-accent) !important;
    background: var(--sm-surface-hover) !important;
    color: var(--sm-text) !important;
}

[data-testid="stButton"] button[kind="primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: var(--sm-accent) !important;
    border-color: var(--sm-accent) !important;
    color: #FFFFFF !important;
}

[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
    background: var(--sm-accent-hover) !important;
    border-color: var(--sm-accent-hover) !important;
    transform: translateY(-1px);
}

[data-testid="stRadio"] label,
[data-testid="stCheckbox"] label,
[data-testid="stToggle"] label {
    color: var(--sm-text) !important;
}

[data-testid="stProgress"] > div > div {
    background: var(--sm-accent) !important;
}

[data-testid="stAlert"] {
    background: var(--sm-surface) !important;
    border-color: var(--sm-border) !important;
    color: var(--sm-text) !important;
}

[data-testid="stMetric"] {
    background: var(--sm-surface);
    border: 1px solid var(--sm-border);
    border-radius: 12px;
    padding: 0.8rem 1rem;
}

hr {
    border-color: var(--sm-border) !important;
}

:focus-visible {
    outline: 2px solid var(--sm-focus) !important;
    outline-offset: 2px;
}

@media (max-width: 640px) {
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        padding-inline: 0.85rem;
    }
    [data-testid="stChatMessage"] {
        padding: 0.8rem;
    }
}
</style>"""
)


def apply_app_theme(dark_mode: bool) -> None:
    """Apply the chosen palette globally for the current Streamlit session."""
    palette = THEMES["dark" if dark_mode else "light"]
    st.html(THEME_CSS.substitute(palette))