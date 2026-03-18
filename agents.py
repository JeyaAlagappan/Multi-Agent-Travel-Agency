# ============================================================
#  AI TRAVEL ASSISTANT v2.0 — AutoGen 0.7.5
#  APIs: Aviationstack (flights), Xotelo (hotels),
#        OpenWeatherMap (weather), Gmail SMTP (email)
#
#  IMPROVEMENTS OVER v1.0:
#  ✅ No hardcoded fake fallbacks — honest error handling
#  ✅ Input validation for dates, IATA codes, etc.
#  ✅ Dynamic email from user input / .env
#  ✅ User preferences (budget tier, travel style, dietary)
#  ✅ LLM-powered itinerary (not if/else templates)
#  ✅ Feedback loop — user can request re-plans
#  ✅ Retry logic on API failures
#  ✅ Orchestration-level error tracking
#  ✅ Streamlit UI support (see app.py)
# ============================================================

import asyncio
import os
import re
import smtplib
import requests
import time
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Optional
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.ui import Console
from dotenv import load_dotenv

load_dotenv()


# ─────────────────────────────────────────────
#  INPUT VALIDATION
# ─────────────────────────────────────────────

# Common IATA codes — expandable
IATA_CODES = {
    "chennai": "MAA", "goa": "GOI", "mumbai": "BOM", "delhi": "DEL",
    "bangalore": "BLR", "bengaluru": "BLR", "hyderabad": "HYD",
    "kolkata": "CCU", "pune": "PNQ", "jaipur": "JAI", "kochi": "COK",
    "ahmedabad": "AMD", "lucknow": "LKO", "varanasi": "VNS",
    "thiruvananthapuram": "TRV", "trivandrum": "TRV", "udaipur": "UDR",
    "amritsar": "ATQ", "srinagar": "SXR", "leh": "IXL",
    "new york": "JFK", "london": "LHR", "dubai": "DXB",
    "singapore": "SIN", "bangkok": "BKK", "tokyo": "NRT",
    "paris": "CDG", "rome": "FCO", "bali": "DPS",
    "kuala lumpur": "KUL", "sydney": "SYD", "hong kong": "HKG",
    "los angeles": "LAX", "san francisco": "SFO", "toronto": "YYZ",
}


def resolve_iata(city: str) -> Optional[str]:
    """Resolve a city name to its IATA code."""
    city_lower = city.strip().lower()
    # Direct IATA code provided (3 uppercase letters)
    if re.match(r'^[A-Z]{3}$', city.strip()):
        return city.strip()
    return IATA_CODES.get(city_lower)


def validate_date(date_str: str) -> tuple[bool, str]:
    """Validate date format and ensure it's not in the past."""
    try:
        date_obj = datetime.strptime(date_str.strip(), "%Y-%m-%d")
        if date_obj.date() < datetime.now().date():
            return False, "Date cannot be in the past."
        if date_obj.date() > (datetime.now() + timedelta(days=365)).date():
            return False, "Date cannot be more than 1 year in the future."
        return True, "Valid"
    except ValueError:
        return False, "Invalid date format. Use YYYY-MM-DD."


def validate_inputs(origin: str, destination: str, date: str,
                    days: str, people: str) -> tuple[bool, list[str]]:
    """Validate all user inputs. Returns (is_valid, list_of_errors)."""
    errors = []

    # Origin
    if not origin.strip():
        errors.append("Starting place is required.")
    elif not resolve_iata(origin):
        errors.append(
            f"Could not resolve '{origin}' to an airport code. "
            f"Try using the IATA code directly (e.g., MAA for Chennai)."
        )

    # Destination
    if not destination.strip():
        errors.append("Destination is required.")
    elif not resolve_iata(destination):
        errors.append(
            f"Could not resolve '{destination}' to an airport code. "
            f"Try using the IATA code directly (e.g., GOI for Goa)."
        )

    # Same origin and destination
    if origin.strip().lower() == destination.strip().lower():
        errors.append("Origin and destination cannot be the same.")

    # Date
    valid, msg = validate_date(date)
    if not valid:
        errors.append(msg)

    # Days
    try:
        d = int(days)
        if d < 1 or d > 30:
            errors.append("Number of days must be between 1 and 30.")
    except ValueError:
        errors.append("Number of days must be a valid integer.")

    # People
    try:
        p = int(people)
        if p < 1 or p > 20:
            errors.append("Number of people must be between 1 and 20.")
    except ValueError:
        errors.append("Number of people must be a valid integer.")

    return (len(errors) == 0, errors)


# ─────────────────────────────────────────────
#  API RETRY HELPER
# ─────────────────────────────────────────────

def api_call_with_retry(func, *args, max_retries=2, delay=2, **kwargs):
    """Retry an API call with exponential backoff."""
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(delay * (attempt + 1))
    raise last_error


# ─────────────────────────────────────────────
#  SHARED MODEL CLIENT
# ─────────────────────────────────────────────

def get_model_client():
    """Create and return the shared model client."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not found in environment. "
            "Please set it in your .env file."
        )
    return OpenAIChatCompletionClient(
        model="gpt-4.1",
        openai_api_key=api_key,
    )


# ============================================================
#  TOOL 1 — FLIGHT SEARCH (Aviationstack)
#  ✅ No fake fallbacks — honest error reporting
#  ✅ Retry logic on transient failures
# ============================================================

def search_flights(
    origin_iata: str,
    destination_iata: str,
    departure_date: str,
    adults: int
) -> str:
    """
    Search flights via Aviationstack API.
    Returns real results or an honest error — never fabricated data.
    """
    api_key = os.getenv("AVIATIONSTACK_API_KEY")
    if not api_key:
        return (
            "⚠️ AVIATIONSTACK_API_KEY not configured. "
            "Flight search is unavailable. "
            "Please add your free API key from aviationstack.com to .env"
        )

    url = "http://api.aviationstack.com/v1/flights"
    params = {
        "access_key": api_key,
        "dep_iata": origin_iata.upper(),
        "arr_iata": destination_iata.upper(),
        "limit": 5,
    }

    try:
        resp = api_call_with_retry(requests.get, url, params=params, timeout=15)
        data = resp.json()

        if "error" in data:
            error_info = data["error"].get("info", "Unknown API error")
            return (
                f"⚠️ Flight API error: {error_info}\n"
                f"Route: {origin_iata} → {destination_iata} on {departure_date}\n"
                f"Suggestion: Verify the IATA codes and try again, "
                f"or check aviationstack.com for API status."
            )

        flights = data.get("data", [])
        if not flights:
            return (
                f"ℹ️ No flight data found for {origin_iata} → {destination_iata}.\n"
                f"This may be due to Aviationstack free-tier limitations "
                f"(limited route coverage).\n"
                f"Suggestion: Check makemytrip.com or google.com/flights "
                f"for flights on {departure_date}.\n"
                f"The budget agent should estimate ₹4,000–₹8,000/person "
                f"for a domestic route of this type."
            )

        result = (
            f"✈️ Flights from {origin_iata} → {destination_iata} "
            f"for {adults} passenger(s):\n"
        )
        for i, flight in enumerate(flights[:3], 1):
            airline = flight.get("airline", {}).get("name", "Unknown")
            flight_num = flight.get("flight", {}).get("iata", "N/A")
            dep_time = flight.get("departure", {}).get("scheduled", "N/A")
            arr_time = flight.get("arrival", {}).get("scheduled", "N/A")
            status = flight.get("flight_status", "scheduled")
            result += (
                f"\n  Option {i}: {airline} {flight_num} | "
                f"Departs {dep_time[:16] if dep_time != 'N/A' else 'N/A'} → "
                f"Arrives {arr_time[:16] if arr_time != 'N/A' else 'N/A'} | "
                f"Status: {status}"
            )
        result += (
            f"\n\n  💡 Book at makemytrip.com or google.com/flights "
            f"for prices on {departure_date}"
        )
        return result

    except requests.exceptions.Timeout:
        return (
            f"⚠️ Flight search timed out for {origin_iata} → {destination_iata}.\n"
            f"Please try again or check google.com/flights directly."
        )
    except Exception as e:
        return (
            f"⚠️ Flight search failed: {str(e)}\n"
            f"Route: {origin_iata} → {destination_iata} on {departure_date}\n"
            f"Please check your internet connection and API key."
        )


# ============================================================
#  TOOL 2 — HOTEL SEARCH (Xotelo)
#  ✅ No fake fallbacks — honest error reporting
#  ✅ Retry logic on transient failures
# ============================================================

def search_hotels(
    city_name: str,
    check_in: str,
    check_out: str,
    adults: int,
    budget_tier: str = "mid-range"
) -> str:
    """
    Search hotels via Xotelo API.
    budget_tier: 'budget', 'mid-range', or 'luxury' — used for recommendations.
    Returns real results or an honest error — never fabricated data.
    """
    try:
        search_url = "https://data.xotelo.com/api/list"
        search_params = {
            "location_key": city_name,
            "offset": 0,
            "limit": 8,  # fetch more so we can filter by budget
        }
        search_resp = api_call_with_retry(
            requests.get, search_url, params=search_params, timeout=15
        )
        search_data = search_resp.json()

        hotels = search_data.get("result", {})
        if not hotels or search_data.get("error"):
            return (
                f"ℹ️ No hotel data found for '{city_name}' via Xotelo.\n"
                f"Dates: {check_in} → {check_out} | Guests: {adults}\n"
                f"Budget preference: {budget_tier}\n"
                f"Suggestion: Search directly on booking.com or agoda.com.\n"
                f"The budget agent should estimate nightly rates based on "
                f"the '{budget_tier}' tier:\n"
                f"  • Budget: ₹1,500–₹3,000/night\n"
                f"  • Mid-range: ₹4,000–₹7,000/night\n"
                f"  • Luxury: ₹8,000–₹15,000+/night"
            )

        result = (
            f"🏨 Hotels in {city_name} ({check_in} → {check_out}) "
            f"for {adults} guest(s) | Preference: {budget_tier}\n"
        )

        hotel_list = list(hotels.items())[:5]
        found_rates = False

        for i, (hotel_key, hotel_info) in enumerate(hotel_list, 1):
            hotel_name = hotel_info.get("name", "Unknown Hotel")

            rates_url = "https://data.xotelo.com/api/rates"
            rates_params = {
                "hotel_key": hotel_key,
                "chk_in": check_in,
                "chk_out": check_out,
            }
            try:
                rates_resp = api_call_with_retry(
                    requests.get, rates_url, params=rates_params, timeout=10
                )
                rates_data = rates_resp.json()
                rates = rates_data.get("result", {}).get("rates", [])

                if rates:
                    found_rates = True
                    cheapest = min(rates, key=lambda x: x.get("rate", 9999999))
                    price = cheapest.get("rate", "N/A")
                    provider = cheapest.get("name", "Booking.com")
                    result += (
                        f"\n  Option {i}: {hotel_name} | "
                        f"₹{price:,.0f}/night via {provider}"
                    )
                else:
                    result += (
                        f"\n  Option {i}: {hotel_name} | "
                        f"Rates unavailable — check booking.com"
                    )
            except Exception:
                result += (
                    f"\n  Option {i}: {hotel_name} | "
                    f"Could not fetch rates"
                )

        if not found_rates:
            result += (
                f"\n\n  ℹ️ Live rates unavailable. "
                f"Check booking.com for confirmed pricing."
            )

        return result

    except requests.exceptions.Timeout:
        return (
            f"⚠️ Hotel search timed out for {city_name}.\n"
            f"Please try again or check booking.com directly."
        )
    except Exception as e:
        return (
            f"⚠️ Hotel search failed: {str(e)}\n"
            f"City: {city_name} | Dates: {check_in} → {check_out}\n"
            f"Please check your internet connection and try again."
        )


# ============================================================
#  TOOL 3 — WEATHER CHECK (OpenWeatherMap)
# ============================================================

def get_weather(city: str) -> str:
    """Get current weather + packing advice for the destination."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return (
            "⚠️ OPENWEATHER_API_KEY not configured. "
            "Weather data unavailable. "
            "Get a free key at openweathermap.org"
        )

    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?q={city}&appid={api_key}&units=metric"
    )

    try:
        resp = api_call_with_retry(requests.get, url, timeout=10)
        if resp.status_code != 200:
            return (
                f"⚠️ Could not fetch weather for '{city}' "
                f"(HTTP {resp.status_code}). "
                f"Check the city name and try again."
            )

        data = resp.json()
        temp = data["main"]["temp"]
        feels = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        condition = data["weather"][0]["description"]
        wind = data["wind"]["speed"]

        # Smart packing advice based on conditions
        tips = []
        if temp > 30:
            tips.append("Light cotton clothes, sunscreen, and a hat are essential")
        elif temp > 20:
            tips.append("Comfortable clothes with a light layer for evenings")
        elif temp > 10:
            tips.append("Bring layers — a jacket or sweater for mornings/evenings")
        else:
            tips.append("Pack warm clothes — thermals, jacket, and warm shoes")

        if humidity > 70:
            tips.append("High humidity — carry quick-dry fabrics")
        if "rain" in condition.lower():
            tips.append("Rain expected — pack an umbrella and waterproof bag")
        if wind > 8:
            tips.append("Windy conditions — secure hats and light items")

        packing = ". ".join(tips) + "."

        return (
            f"🌤️ Weather in {city}: {condition}, {temp}°C "
            f"(feels like {feels}°C), "
            f"humidity {humidity}%, wind {wind} m/s.\n"
            f"🎒 Packing tips: {packing}"
        )

    except Exception as e:
        return f"⚠️ Weather check failed: {str(e)}"


# ============================================================
#  TOOL 4 — ITINERARY BUILDER (LLM-Powered)
#  ✅ Replaced hardcoded if/else with LLM generation
#  ✅ Incorporates user preferences (travel style, dietary, budget)
# ============================================================

def build_itinerary(
    destination: str,
    days: int,
    people: int,
    travel_style: str = "balanced",
    dietary_preferences: str = "none",
    budget_tier: str = "mid-range",
    interests: str = "general sightseeing"
) -> str:
    """
    Build a destination-aware, preference-driven itinerary.
    Uses the LLM via a secondary API call for intelligent planning.

    Parameters:
        destination: City/place name
        days: Number of days
        people: Number of travelers
        travel_style: 'relaxed', 'balanced', or 'adventure'
        dietary_preferences: e.g. 'vegetarian', 'vegan', 'halal', 'none'
        budget_tier: 'budget', 'mid-range', or 'luxury'
        interests: e.g. 'history, beaches, food tours'
    """
    # Build a rich prompt for the LLM
    prompt = f"""Create a detailed {days}-day itinerary for {people} people visiting {destination}.

PREFERENCES:
- Travel style: {travel_style}
- Budget: {budget_tier}
- Dietary needs: {dietary_preferences}
- Interests: {interests}

REQUIREMENTS:
- Use REAL places, restaurants, and attractions specific to {destination}
- Include actual landmark/restaurant names (not generic placeholders)
- For '{travel_style}' style: {"keep pace slow, add rest time, no early mornings" if travel_style == "relaxed" else "mix activities and rest" if travel_style == "balanced" else "pack in adventures, early starts, more activities"}
- Include timing for each activity (Morning/Afternoon/Evening)
- Add 1 restaurant recommendation per meal (matching dietary: {dietary_preferences})
- Budget-appropriate suggestions for '{budget_tier}' tier
- Add a rest/pool day every 3rd day for trips > 3 days
- Day 1 should be arrival + light exploration
- Last day should be checkout + departure

FORMAT each day as:
Day X — [Theme]
  🌅 Morning: [Activity + specific place name + timing]
  🍽️ Lunch: [Restaurant name + cuisine type]
  🎡 Afternoon: [Activity + place]
  🌙 Evening: [Activity + dinner spot]

End with 3 practical tips specific to {destination}.
"""

    # Try to use OpenAI directly for itinerary generation
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("No API key")

        import openai
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert travel planner who knows "
                        "specific destinations deeply. Create detailed, "
                        "realistic itineraries with REAL place names."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=2000,
            temperature=0.7,
        )
        itinerary = response.choices[0].message.content
        return f"📅 {days}-Day Itinerary for {destination} ({people} people)\n{'━' * 50}\n{itinerary}"

    except Exception as e:
        # Fallback: return the prompt context so the calling agent
        # can generate the itinerary itself using its own LLM context
        return (
            f"📅 ITINERARY REQUEST for {destination}:\n"
            f"Please generate a {days}-day itinerary for {people} people.\n"
            f"Style: {travel_style} | Budget: {budget_tier} | "
            f"Dietary: {dietary_preferences} | Interests: {interests}\n"
            f"Use real {destination}-specific places and restaurants.\n"
            f"(Direct LLM itinerary generation unavailable: {str(e)[:100]})"
        )


# ============================================================
#  TOOL 5 — BUDGET CALCULATOR (Preference-Aware)
#  ✅ Budget estimates adjust based on user's budget tier
# ============================================================

# Cost matrices by budget tier (INR per person per day)
BUDGET_TIERS = {
    "budget": {
        "food_per_person_per_day": 500,
        "activity_per_person_per_day": 300,
        "transport_per_day": 400,
        "misc": 1000,
        "flight_multiplier": 0.8,    # assume cheaper bookings
        "hotel_note": "Hostels, guesthouses, budget hotels",
    },
    "mid-range": {
        "food_per_person_per_day": 800,
        "activity_per_person_per_day": 500,
        "transport_per_day": 600,
        "misc": 2000,
        "flight_multiplier": 1.0,
        "hotel_note": "3-4 star hotels, good amenities",
    },
    "luxury": {
        "food_per_person_per_day": 1500,
        "activity_per_person_per_day": 1000,
        "transport_per_day": 1200,
        "misc": 5000,
        "flight_multiplier": 1.5,   # premium/business class
        "hotel_note": "5-star resorts, premium experiences",
    },
}


def calculate_budget(
    flight_cost_per_person: float,
    hotel_cost_total: float,
    num_people: int,
    num_days: int,
    budget_tier: str = "mid-range"
) -> str:
    """
    Calculate a detailed budget breakdown based on the selected tier.
    Adjusts food, activity, transport estimates per tier.
    """
    tier = BUDGET_TIERS.get(budget_tier, BUDGET_TIERS["mid-range"])

    total_flights = flight_cost_per_person * num_people * tier["flight_multiplier"]
    total_food = tier["food_per_person_per_day"] * num_people * num_days
    total_activity = tier["activity_per_person_per_day"] * num_people * num_days
    total_transport = tier["transport_per_day"] * num_days
    total_misc = tier["misc"]

    grand_total = (
        total_flights + hotel_cost_total
        + total_food + total_activity
        + total_transport + total_misc
    )

    buffer = grand_total * 0.1

    return (
        f"💰 Budget Breakdown — {budget_tier.upper()} tier\n"
        f"   ({num_people} people, {num_days} days)\n"
        f"{'─' * 40}\n"
        f"  ✈️  Flights      : ₹{total_flights:,.0f}  "
        f"(₹{flight_cost_per_person:,.0f}/person)\n"
        f"  🏨 Hotels       : ₹{hotel_cost_total:,.0f}  "
        f"({tier['hotel_note']})\n"
        f"  🍽️  Food         : ₹{total_food:,.0f}  "
        f"(₹{tier['food_per_person_per_day']}/person/day)\n"
        f"  🎡 Activities   : ₹{total_activity:,.0f}  "
        f"(₹{tier['activity_per_person_per_day']}/person/day)\n"
        f"  🚗 Local travel : ₹{total_transport:,.0f}  "
        f"(₹{tier['transport_per_day']}/day)\n"
        f"  🛍️  Misc/Shopping: ₹{total_misc:,.0f}\n"
        f"{'─' * 40}\n"
        f"  💵 GRAND TOTAL  : ₹{grand_total:,.0f}\n"
        f"  🛡️  Buffer (10%) : ₹{buffer:,.0f}\n"
        f"  📊 Recommended  : ₹{grand_total + buffer:,.0f}\n"
    )


# ============================================================
#  TOOL 6 — SEND EMAIL (Dynamic recipient)
#  ✅ Recipient from user input, not hardcoded
# ============================================================

def send_email_summary(
    travel_summary: str,
    recipient_email: str = ""
) -> str:
    """
    Send the complete travel plan via Gmail SMTP.
    Recipient email is provided by the user — not hardcoded.
    """
    sender_email = os.getenv("GMAIL_ADDRESS")
    app_password = os.getenv("GMAIL_APP_PASSWORD")

    if not sender_email or not app_password:
        return (
            "⚠️ Gmail credentials not configured.\n"
            "To enable email:\n"
            "  1. Add GMAIL_ADDRESS to .env\n"
            "  2. Add GMAIL_APP_PASSWORD to .env\n"
            "  (Google Account → Security → 2FA → App Passwords)"
        )

    if not recipient_email or "@" not in recipient_email:
        return (
            "⚠️ No valid recipient email provided. "
            "Please provide an email address to send the plan to."
        )

    html_body = f"""
    <html><body style="font-family: 'Segoe UI', Tahoma, Geneva, sans-serif; 
                        max-width: 700px; margin: 0 auto; padding: 20px;">
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 30px; border-radius: 12px; color: white; text-align: center;">
        <h1 style="margin: 0;">🌍 Your AI Travel Plan</h1>
        <p style="margin: 10px 0 0 0; opacity: 0.9;">
            Powered by AI Travel Assistant v2.0
        </p>
    </div>
    <div style="background: #f8f9fa; padding: 25px; border-radius: 0 0 12px 12px;
                border: 1px solid #e9ecef;">
        <pre style="font-family: 'Consolas', monospace; font-size: 14px; 
                    line-height: 1.8; white-space: pre-wrap; word-wrap: break-word;">
{travel_summary}
        </pre>
    </div>
    <p style="color: #6c757d; font-size: 12px; text-align: center; margin-top: 20px;">
        Generated by AI Travel Assistant v2.0 — AutoGen + OpenAI<br/>
        Have a wonderful trip! ✈️
    </p>
    </body></html>
    """

    message = MIMEMultipart("alternative")
    message["Subject"] = "✈️ Your AI Travel Plan — Ready to Go!"
    message["From"] = sender_email
    message["To"] = recipient_email
    message.attach(MIMEText(travel_summary, "plain"))
    message.attach(MIMEText(html_body, "html"))

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender_email, app_password)
            server.sendmail(sender_email, recipient_email, message.as_string())
        return f"✅ Travel plan sent to {recipient_email}!"
    except smtplib.SMTPAuthenticationError:
        return (
            "❌ Gmail authentication failed. "
            "Check your GMAIL_APP_PASSWORD in .env. "
            "Make sure 2FA is enabled and you're using an App Password."
        )
    except Exception as e:
        return f"❌ Email failed: {str(e)}"


# ============================================================
#  AGENT FACTORY — Creates agents with user preferences
# ============================================================

def create_agents(
    user_prefs: dict,
    recipient_email: str = ""
):
    """
    Create all agents with user preferences baked into system prompts.

    user_prefs: {
        'budget_tier': 'budget' | 'mid-range' | 'luxury',
        'travel_style': 'relaxed' | 'balanced' | 'adventure',
        'dietary': str,
        'interests': str,
    }
    """
    model_client = get_model_client()

    budget = user_prefs.get("budget_tier", "mid-range")
    style = user_prefs.get("travel_style", "balanced")
    dietary = user_prefs.get("dietary", "none")
    interests = user_prefs.get("interests", "general sightseeing")

    prefs_context = (
        f"\n\nUSER PREFERENCES (use these in all responses):\n"
        f"  Budget tier: {budget}\n"
        f"  Travel style: {style}\n"
        f"  Dietary needs: {dietary}\n"
        f"  Interests: {interests}\n"
    )

    # --- Agent 1: Coordinator ---
    coordinator = AssistantAgent(
        name="TravelCoordinator",
        model_client=model_client,
        system_message=(
            "You are the lead travel coordinator. "
            "When a user provides trip details, delegate IN ORDER:\n"
            "1. FlightAgent → search flights\n"
            "2. HotelAgent → search hotels\n"
            "3. WeatherAgent → check weather\n"
            "4. ItineraryAgent → build itinerary\n"
            "5. BudgetAgent → calculate budget\n"
            "6. SummaryAgent → compile and send email\n\n"
            "IMPORTANT: If any agent reports an error or missing data, "
            "note it and continue with the next agent. "
            "Do NOT stop the pipeline for a single failure.\n"
            "Do NOT handle tasks yourself — only delegate.\n"
            "If the user provides feedback like 'make it cheaper' or "
            "'add more adventure', re-delegate to the relevant agents "
            "with updated instructions."
            + prefs_context
        ),
    )

    # --- Agent 2: Flight Agent ---
    flight_agent = AssistantAgent(
        name="FlightAgent",
        model_client=model_client,
        tools=[search_flights],
        reflect_on_tool_use=True,
        system_message=(
            "You are a flight search specialist. "
            "Call search_flights with correct IATA codes and date.\n"
            "Common codes: Chennai=MAA, Goa=GOI, Mumbai=BOM, Delhi=DEL, "
            "Bangalore=BLR, Hyderabad=HYD, Kolkata=CCU, Kochi=COK.\n"
            "If the API returns an error or no results, report honestly "
            "— NEVER fabricate flight data.\n"
            "Present results clearly with airline, time, and status.\n"
            "If no live data, provide a realistic price range estimate "
            "and direct the user to booking sites."
            + prefs_context
        ),
    )

    # --- Agent 3: Hotel Agent ---
    hotel_agent = AssistantAgent(
        name="HotelAgent",
        model_client=model_client,
        tools=[search_hotels],
        reflect_on_tool_use=True,
        system_message=(
            "You are a hotel search specialist. "
            "Call search_hotels with city name and dates.\n"
            f"User's budget preference: {budget} — prioritize "
            f"{'affordable options' if budget == 'budget' else 'quality comfort' if budget == 'mid-range' else 'premium luxury stays'}.\n"
            "If the API returns no results, report honestly and suggest "
            "checking booking.com directly.\n"
            "NEVER fabricate hotel listings."
            + prefs_context
        ),
    )

    # --- Agent 4: Weather Agent ---
    weather_agent = AssistantAgent(
        name="WeatherAgent",
        model_client=model_client,
        tools=[get_weather],
        reflect_on_tool_use=True,
        system_message=(
            "You are a weather specialist. "
            "Call get_weather for the destination city.\n"
            "Provide a friendly weather summary with packing tips.\n"
            "Tailor advice to the travel style: "
            f"'{style}' — "
            f"{'comfort-focused tips' if style == 'relaxed' else 'activity-ready tips' if style == 'adventure' else 'versatile packing tips'}.\n"
            "NEVER return raw JSON."
        ),
    )

    # --- Agent 5: Itinerary Agent (LLM-Powered) ---
    itinerary_agent = AssistantAgent(
        name="ItineraryAgent",
        model_client=model_client,
        tools=[build_itinerary],
        reflect_on_tool_use=True,
        system_message=(
            "You are an expert travel itinerary planner. "
            "Call build_itinerary with ALL parameters including "
            f"travel_style='{style}', dietary_preferences='{dietary}', "
            f"budget_tier='{budget}', interests='{interests}'.\n"
            "The itinerary MUST use real, specific places and restaurants "
            "for the destination — never generic placeholders.\n"
            "If the tool returns a generation request, create the "
            "itinerary yourself using your knowledge of the destination."
            + prefs_context
        ),
    )

    # --- Agent 6: Budget Agent ---
    budget_agent = AssistantAgent(
        name="BudgetAgent",
        model_client=model_client,
        tools=[calculate_budget],
        reflect_on_tool_use=True,
        system_message=(
            "You are a travel budget analyst. "
            "Based on flight/hotel data from the conversation, "
            f"call calculate_budget with budget_tier='{budget}'.\n"
            "If flight/hotel prices weren't available from APIs, "
            "use reasonable estimates:\n"
            "  • Domestic flights: ₹3,500–₹8,000/person\n"
            "  • Hotels: Budget ₹1,500–₹3,000, Mid ₹4,000–₹7,000, "
            "Luxury ₹8,000–₹15,000+/night\n"
            "Present a clean breakdown. NEVER return raw tool output."
            + prefs_context
        ),
    )

    # --- Agent 7: Summary + Email ---
    email_target = recipient_email or "user"
    summary_agent = AssistantAgent(
        name="SummaryAgent",
        model_client=model_client,
        tools=[send_email_summary],
        reflect_on_tool_use=True,
        system_message=(
            "You are the final travel plan compiler.\n"
            "Collect ALL info from the conversation: "
            "flights, hotels, weather, itinerary, budget.\n"
            "Compile a clean, complete summary string.\n"
            f"Then call send_email_summary with that summary and "
            f"recipient_email='{recipient_email}'.\n"
            "If email fails, still print the full plan.\n"
            "End your final message with: TRAVEL_PLAN_COMPLETE"
            + prefs_context
        ),
    )

    return {
        "coordinator": coordinator,
        "flight_agent": flight_agent,
        "hotel_agent": hotel_agent,
        "weather_agent": weather_agent,
        "itinerary_agent": itinerary_agent,
        "budget_agent": budget_agent,
        "summary_agent": summary_agent,
        "model_client": model_client,
    }


# ============================================================
#  TEAM BUILDER
# ============================================================

def create_team(agents_dict: dict):
    """Create the SelectorGroupChat team with all agents."""
    termination = TextMentionTermination("TRAVEL_PLAN_COMPLETE")

    team = SelectorGroupChat(
        participants=[
            agents_dict["coordinator"],
            agents_dict["flight_agent"],
            agents_dict["hotel_agent"],
            agents_dict["weather_agent"],
            agents_dict["itinerary_agent"],
            agents_dict["budget_agent"],
            agents_dict["summary_agent"],
        ],
        model_client=agents_dict["model_client"],
        termination_condition=termination,
    )
    return team


# ============================================================
#  FEEDBACK LOOP — Re-plan based on user feedback
# ============================================================

async def handle_feedback(team, feedback: str):
    """
    Allow users to request changes after initial plan.
    E.g., 'make it cheaper', 'add more beaches', 'switch to luxury'
    """
    feedback_task = (
        f"The user has reviewed the travel plan and wants changes:\n"
        f"FEEDBACK: {feedback}\n\n"
        f"Please re-plan the affected parts based on this feedback. "
        f"Only re-do what's needed — don't repeat unchanged parts.\n"
        f"When done, end with TRAVEL_PLAN_COMPLETE"
    )
    result = await team.run(task=feedback_task)
    return result


# ============================================================
#  CLI MAIN — Terminal interface with validation + feedback loop
# ============================================================

async def main():
    print("=" * 60)
    print("  🌍 AI TRAVEL ASSISTANT v2.0 — Powered by AutoGen 0.7.5")
    print("  ✨ Now with preferences, validation & feedback loops")
    print("=" * 60)

    # ── Collect & validate travel details ──
    while True:
        print("\n📋 Travel Details:\n")
        origin = input("  📍 Starting place (e.g. Chennai)       : ").strip()
        destination = input("  🗺️  Destination (e.g. Goa)              : ").strip()
        date = input("  📅 Travel date (YYYY-MM-DD)            : ").strip()
        days = input("  🌙 Number of days (1-30)               : ").strip()
        people = input("  👨‍👩‍👧 Number of people (1-20)              : ").strip()

        is_valid, errors = validate_inputs(origin, destination, date, days, people)
        if is_valid:
            break
        print("\n  ❌ Please fix the following:")
        for err in errors:
            print(f"     • {err}")

    # ── Collect preferences ──
    print("\n🎨 Travel Preferences:\n")
    print("  Budget tiers: [1] Budget  [2] Mid-range  [3] Luxury")
    budget_choice = input("  💰 Budget tier (1/2/3, default=2)      : ").strip()
    budget_map = {"1": "budget", "2": "mid-range", "3": "luxury"}
    budget_tier = budget_map.get(budget_choice, "mid-range")

    print("\n  Travel styles: [1] Relaxed  [2] Balanced  [3] Adventure")
    style_choice = input("  🧳 Travel style (1/2/3, default=2)     : ").strip()
    style_map = {"1": "relaxed", "2": "balanced", "3": "adventure"}
    travel_style = style_map.get(style_choice, "balanced")

    dietary = input(
        "  🥗 Dietary needs (e.g. vegetarian, none) : "
    ).strip() or "none"
    interests = input(
        "  🎯 Interests (e.g. beaches, history)    : "
    ).strip() or "general sightseeing"
    email = input(
        "  📧 Email for plan (or press Enter to skip): "
    ).strip()

    user_prefs = {
        "budget_tier": budget_tier,
        "travel_style": travel_style,
        "dietary": dietary,
        "interests": interests,
    }

    # ── Create agents & team ──
    print("\n" + "=" * 60)
    print("  🤖 Creating AI agents with your preferences...")
    print("=" * 60 + "\n")

    agents = create_agents(user_prefs, recipient_email=email)
    team = create_team(agents)

    # ── Build the task ──
    origin_iata = resolve_iata(origin) or origin
    dest_iata = resolve_iata(destination) or destination

    task = (
        f"Plan a complete trip with the following details:\n"
        f"  - Origin       : {origin} ({origin_iata})\n"
        f"  - Destination  : {destination} ({dest_iata})\n"
        f"  - Travel date  : {date}\n"
        f"  - Duration     : {days} days\n"
        f"  - Travelers    : {people}\n"
        f"  - Budget tier  : {budget_tier}\n"
        f"  - Travel style : {travel_style}\n"
        f"  - Dietary needs: {dietary}\n"
        f"  - Interests    : {interests}\n"
        f"  - Email        : {email or 'not provided — skip email'}\n\n"
        f"Find: flights, hotels, weather, a {travel_style} itinerary "
        f"tailored to '{interests}', budget breakdown at '{budget_tier}' level"
        f"{', and send everything to ' + email if email else ''}."
    )

    await Console(team.run_stream(task=task))

    # ── Feedback Loop ──
    print("\n" + "=" * 60)
    print("  ✅ Initial plan complete!")
    print("=" * 60)

    while True:
        print("\n  💬 Want changes? (e.g. 'make it cheaper', 'add beaches')")
        feedback = input("  ✏️  Feedback (or 'done' to finish): ").strip()

        if feedback.lower() in ("done", "exit", "quit", "no", ""):
            break

        print(f"\n  🔄 Re-planning based on: '{feedback}'...\n")
        team = create_team(create_agents(user_prefs, email))
        await Console(
            team.run_stream(
                task=(
                    f"Original trip: {origin} → {destination}, {days} days, "
                    f"{people} people, {budget_tier} budget.\n"
                    f"USER FEEDBACK: {feedback}\n"
                    f"Re-plan the affected parts. End with TRAVEL_PLAN_COMPLETE"
                )
            )
        )

    print("\n" + "=" * 60)
    print("  🎉 Have an amazing trip! Safe travels! ✈️")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
