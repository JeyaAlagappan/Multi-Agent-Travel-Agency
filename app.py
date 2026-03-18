# ============================================================
#  AI TRAVEL ASSISTANT v2.0 — Streamlit UI
#  A polished, demo-ready interface for the multi-agent system
# ============================================================

import streamlit as st
import asyncio
import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Import from our agents module
from agents import (
    validate_inputs,
    resolve_iata,
    create_agents,
    create_team,
    IATA_CODES,
)

load_dotenv()

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="AI Travel Assistant",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────

st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        font-size: 2.2rem;
        margin: 0;
    }
    .main-header p {
        opacity: 0.9;
        margin: 0.5rem 0 0 0;
    }

    /* Agent message cards */
    .agent-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 1rem 1.25rem;
        border-radius: 0 8px 8px 0;
        margin: 0.75rem 0;
    }
    .agent-card.error {
        border-left-color: #e74c3c;
        background: #fdf0ef;
    }
    .agent-card.success {
        border-left-color: #27ae60;
        background: #f0fdf4;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .status-running { background: #fff3cd; color: #856404; }
    .status-done { background: #d4edda; color: #155724; }
    .status-error { background: #f8d7da; color: #721c24; }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #f0f2f6;
    }

    /* Hide default streamlit elements */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🌍 AI Travel Assistant v2.0</h1>
    <p>Multi-Agent Trip Planner — Powered by AutoGen + OpenAI</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "plan_generated" not in st.session_state:
    st.session_state.plan_generated = False
if "plan_result" not in st.session_state:
    st.session_state.plan_result = None


# ─────────────────────────────────────────────
#  SIDEBAR — Travel Details + Preferences
# ─────────────────────────────────────────────

with st.sidebar:
    st.header("📋 Trip Details")

    # Get sorted list of supported cities
    cities = sorted(set(
        k.title() for k in IATA_CODES.keys()
        if k not in ("blr", "trv")  # skip aliases
    ))

    origin = st.selectbox(
        "📍 Starting Place",
        options=cities,
        index=cities.index("Chennai") if "Chennai" in cities else 0,
    )

    destination = st.selectbox(
        "🗺️ Destination",
        options=cities,
        index=cities.index("Goa") if "Goa" in cities else 1,
    )

    col1, col2 = st.columns(2)
    with col1:
        travel_date = st.date_input(
            "📅 Travel Date",
            value=datetime.now().date() + timedelta(days=14),
            min_value=datetime.now().date(),
            max_value=datetime.now().date() + timedelta(days=365),
        )
    with col2:
        days = st.number_input("🌙 Days", min_value=1, max_value=30, value=4)

    people = st.number_input("👨‍👩‍👧 Travelers", min_value=1, max_value=20, value=2)

    st.divider()
    st.header("🎨 Preferences")

    budget_tier = st.select_slider(
        "💰 Budget Tier",
        options=["budget", "mid-range", "luxury"],
        value="mid-range",
    )

    travel_style = st.select_slider(
        "🧳 Travel Style",
        options=["relaxed", "balanced", "adventure"],
        value="balanced",
    )

    dietary = st.text_input(
        "🥗 Dietary Needs",
        value="none",
        placeholder="e.g. vegetarian, vegan, halal",
    )

    interests = st.text_input(
        "🎯 Interests",
        value="general sightseeing",
        placeholder="e.g. beaches, history, food tours",
    )

    st.divider()
    st.header("📧 Email (Optional)")

    email = st.text_input(
        "Send plan to",
        value="",
        placeholder="your.email@gmail.com",
    )

    st.divider()

    # Validate inputs
    date_str = travel_date.strftime("%Y-%m-%d")
    is_valid, errors = validate_inputs(
        origin, destination, date_str, str(days), str(people)
    )

    if not is_valid:
        for err in errors:
            st.error(f"⚠️ {err}")

    plan_button = st.button(
        "🚀 Plan My Trip!",
        use_container_width=True,
        disabled=not is_valid,
        type="primary",
    )


# ─────────────────────────────────────────────
#  ASYNC RUNNER for Streamlit
# ─────────────────────────────────────────────

async def run_travel_plan(task, agents_dict):
    """Run the agent team and collect messages."""
    team = create_team(agents_dict)
    result = await team.run(task=task)
    return result


# ─────────────────────────────────────────────
#  MAIN AREA — Agent Execution & Results
# ─────────────────────────────────────────────

if plan_button:
    st.session_state.plan_generated = False
    st.session_state.messages = []

    # Build preferences
    user_prefs = {
        "budget_tier": budget_tier,
        "travel_style": travel_style,
        "dietary": dietary,
        "interests": interests,
    }

    origin_iata = resolve_iata(origin) or origin
    dest_iata = resolve_iata(destination) or destination

    task = (
        f"Plan a complete trip:\n"
        f"  - Origin       : {origin} ({origin_iata})\n"
        f"  - Destination  : {destination} ({dest_iata})\n"
        f"  - Travel date  : {date_str}\n"
        f"  - Duration     : {days} days\n"
        f"  - Travelers    : {people}\n"
        f"  - Budget tier  : {budget_tier}\n"
        f"  - Travel style : {travel_style}\n"
        f"  - Dietary needs: {dietary}\n"
        f"  - Interests    : {interests}\n"
        f"  - Email        : {email or 'not provided'}\n\n"
        f"Find: flights, hotels, weather, a {travel_style} itinerary "
        f"tailored to '{interests}', budget breakdown at '{budget_tier}' level"
        f"{', and send to ' + email if email else ''}."
    )

    # Show progress
    with st.status("🤖 AI Agents are planning your trip...", expanded=True) as status:
        st.write("🎯 **Coordinator** is delegating tasks...")

        try:
            agents_dict = create_agents(user_prefs, recipient_email=email)
            result = asyncio.run(run_travel_plan(task, agents_dict))

            # Process agent messages
            agent_icons = {
                "TravelCoordinator": "🎯",
                "FlightAgent": "✈️",
                "HotelAgent": "🏨",
                "WeatherAgent": "🌤️",
                "ItineraryAgent": "📅",
                "BudgetAgent": "💰",
                "SummaryAgent": "📬",
            }

            for msg in result.messages:
                source = getattr(msg, "source", "System")
                content = getattr(msg, "content", str(msg))
                icon = agent_icons.get(source, "🤖")

                if isinstance(content, str) and content.strip():
                    st.write(f"{icon} **{source}**")
                    st.markdown(
                        f'<div class="agent-card">{content[:500]}</div>',
                        unsafe_allow_html=True,
                    )

            status.update(
                label="✅ Trip planning complete!",
                state="complete",
                expanded=False,
            )

            st.session_state.plan_generated = True
            st.session_state.plan_result = result

        except EnvironmentError as e:
            status.update(label="❌ Configuration Error", state="error")
            st.error(f"⚠️ {str(e)}")
        except Exception as e:
            status.update(label="❌ Planning Failed", state="error")
            st.error(f"Something went wrong: {str(e)}")

    # Display final plan
    if st.session_state.plan_generated and st.session_state.plan_result:
        st.divider()
        st.header("📋 Your Complete Travel Plan")

        result = st.session_state.plan_result
        final_msg = result.messages[-1] if result.messages else None

        if final_msg:
            content = getattr(final_msg, "content", str(final_msg))
            if isinstance(content, str):
                st.markdown(content.replace("TRAVEL_PLAN_COMPLETE", ""))

        # Download option
        plan_text = "\n\n".join(
            f"[{getattr(m, 'source', 'System')}]\n{getattr(m, 'content', '')}"
            for m in result.messages
            if isinstance(getattr(m, "content", ""), str)
            and getattr(m, "content", "").strip()
        )
        st.download_button(
            label="📥 Download Full Plan (.txt)",
            data=plan_text,
            file_name=f"travel_plan_{destination}_{date_str}.txt",
            mime="text/plain",
        )


# ─────────────────────────────────────────────
#  FEEDBACK SECTION
# ─────────────────────────────────────────────

if st.session_state.plan_generated:
    st.divider()
    st.header("💬 Want Changes?")
    st.caption(
        "Tell the agents what to adjust — e.g. 'make it cheaper', "
        "'add more beach activities', 'switch to luxury hotels'"
    )

    col1, col2 = st.columns([4, 1])
    with col1:
        feedback = st.text_input(
            "Your feedback",
            placeholder="e.g. 'Make it cheaper and add more food tours'",
            label_visibility="collapsed",
        )
    with col2:
        replan_button = st.button("🔄 Re-plan", use_container_width=True)

    if replan_button and feedback:
        with st.status("🔄 Re-planning based on your feedback...", expanded=True):
            try:
                user_prefs = {
                    "budget_tier": budget_tier,
                    "travel_style": travel_style,
                    "dietary": dietary,
                    "interests": interests,
                }
                agents_dict = create_agents(user_prefs, recipient_email=email)
                feedback_task = (
                    f"Original trip: {origin} → {destination}, "
                    f"{days} days, {people} people.\n"
                    f"USER FEEDBACK: {feedback}\n"
                    f"Re-plan the affected parts. End with TRAVEL_PLAN_COMPLETE"
                )
                result = asyncio.run(run_travel_plan(feedback_task, agents_dict))

                for msg in result.messages:
                    source = getattr(msg, "source", "System")
                    content = getattr(msg, "content", str(msg))
                    if isinstance(content, str) and content.strip():
                        st.write(f"🤖 **{source}**: {content[:500]}")

                st.session_state.plan_result = result

            except Exception as e:
                st.error(f"Re-planning failed: {str(e)}")


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────

st.divider()
st.markdown(
    """
    <div style="text-align: center; color: #6c757d; font-size: 0.85rem;">
        <p>
            AI Travel Assistant v2.0 — Built with 
            <strong>AutoGen 0.7.5</strong> + <strong>OpenAI GPT-4.1</strong> + 
            <strong>Streamlit</strong><br/>
            7 Specialized Agents • Real API Integrations • 
            Preference-Aware Planning • Feedback Loops
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
