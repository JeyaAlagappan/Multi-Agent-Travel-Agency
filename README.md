# 🌍 AI Travel Assistant v2.0

> A multi-agent AI system that plans complete trips using 7 specialized agents, real API integrations, and a Streamlit UI — built with [AutoGen 0.7.5](https://github.com/microsoft/autogen) + OpenAI GPT-4.1.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![AutoGen](https://img.shields.io/badge/AutoGen-0.7.5-green)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ What It Does

You provide your trip details and preferences → 7 AI agents collaborate to produce:

| Agent | Role | Data Source |
|-------|------|-------------|
| 🎯 **TravelCoordinator** | Orchestrates the pipeline, delegates tasks | — |
| ✈️ **FlightAgent** | Searches real flights by route | Aviationstack API |
| 🏨 **HotelAgent** | Finds hotels with live pricing | Xotelo API |
| 🌤️ **WeatherAgent** | Checks weather + packing advice | OpenWeatherMap API |
| 📅 **ItineraryAgent** | Builds destination-specific day plans | LLM-powered (GPT-4.1) |
| 💰 **BudgetAgent** | Calculates tier-aware cost breakdown | Rule-based + LLM |
| 📬 **SummaryAgent** | Compiles everything + sends email | Gmail SMTP |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INPUT                               │
│  Origin • Destination • Date • Days • People • Preferences      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  Streamlit  │  ← Web UI (app.py)
                    │     UI      │  ← CLI also available (agents.py)
                    └──────┬──────┘
                           │
                ┌──────────▼──────────┐
                │  Input Validation   │  ← Date, IATA, range checks
                └──────────┬──────────┘
                           │
              ┌────────────▼────────────┐
              │   SelectorGroupChat     │  ← AutoGen orchestration
              │   (Dynamic agent        │
              │    selection per turn)   │
              └────────────┬────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
   ┌────▼────┐      ┌─────▼─────┐     ┌─────▼─────┐
   │ Flight  │      │  Hotel    │     │ Weather   │
   │ Agent   │      │  Agent    │     │  Agent    │
   │         │      │           │     │           │
   │ Aviate  │      │  Xotelo   │     │ OpenWeath │
   │ stack   │      │  API      │     │ erMap API │
   └────┬────┘      └─────┬─────┘     └─────┬─────┘
        │                 │                  │
        └────────┬────────┘──────────────────┘
                 │
          ┌──────▼──────┐
          │  Itinerary  │  ← LLM-generated, destination-specific
          │   Agent     │     Uses real place names & restaurants
          └──────┬──────┘
                 │
          ┌──────▼──────┐
          │   Budget    │  ← Tier-aware (budget/mid/luxury)
          │   Agent     │     Adjusts all cost estimates
          └──────┬──────┘
                 │
          ┌──────▼──────┐
          │  Summary    │  ── Gmail SMTP ──▶ 📧 User's inbox
          │   Agent     │
          └──────┬──────┘
                 │
          ┌──────▼──────┐
          │  FEEDBACK   │  ← "Make it cheaper" / "Add beaches"
          │   LOOP      │     Re-triggers relevant agents only
          └─────────────┘
```

---

## 🚀 Key Features

### vs. Typical Tutorial Projects

| Feature | v1.0 (Basic) | v2.0 (This Project) |
|---------|:---:|:---:|
| Multi-agent orchestration | ✅ | ✅ |
| Real API integrations | ✅ | ✅ |
| Input validation | ❌ | ✅ |
| Honest error handling (no fake data) | ❌ | ✅ |
| User preferences (budget/style/diet) | ❌ | ✅ |
| LLM-powered itinerary (not templates) | ❌ | ✅ |
| Feedback loop (re-planning) | ❌ | ✅ |
| Streamlit Web UI | ❌ | ✅ |
| Dynamic email recipient | ❌ | ✅ |
| Retry logic on API failures | ❌ | ✅ |
| Downloadable plan export | ❌ | ✅ |
| Production-ready code structure | ❌ | ✅ |

---

## 📦 Setup

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/ai-travel-assistant.git
cd ai-travel-assistant
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env with your keys:
```

| Key | Where to Get It | Cost |
|-----|----------------|------|
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com/api-keys) | Pay-per-use |
| `AVIATIONSTACK_API_KEY` | [aviationstack.com](https://aviationstack.com/signup/free) | Free tier |
| `OPENWEATHER_API_KEY` | [openweathermap.org](https://openweathermap.org/api) | Free tier |
| `GMAIL_ADDRESS` | Your Gmail | Free |
| `GMAIL_APP_PASSWORD` | Google Account → Security → App Passwords | Free |

### 3. Run

**Web UI (recommended):**
```bash
streamlit run app.py
```

**CLI mode:**
```bash
python agents.py
```

---

## 🎮 Usage Examples

### Budget Backpacker
```
Origin: Delhi  →  Destination: Goa
Budget: budget  |  Style: adventure  |  Days: 5
Dietary: vegetarian  |  Interests: beaches, nightlife, water sports
```

### Family Vacation
```
Origin: Chennai  →  Destination: Jaipur
Budget: mid-range  |  Style: relaxed  |  Days: 4
Dietary: none  |  Interests: history, palaces, local food
```

### Luxury Honeymoon
```
Origin: Mumbai  →  Destination: Bali
Budget: luxury  |  Style: balanced  |  Days: 7
Dietary: none  |  Interests: spa, beaches, fine dining, temples
```

---

## 🧠 Technical Highlights

### Why SelectorGroupChat?
Unlike sequential pipelines, `SelectorGroupChat` uses an LLM to dynamically decide which agent speaks next based on conversation context. This means:
- Agents can be re-invoked during feedback loops
- The coordinator can skip failed steps gracefully
- The flow adapts to available data

### Honest Error Handling
Every API tool returns truthful results:
- **API success** → real data presented clearly
- **API failure** → honest error + actionable suggestions (e.g., "check google.com/flights")
- **Never** fabricates fake flight numbers, hotel names, or prices

### Preference-Aware Pipeline
User preferences (budget tier, travel style, dietary needs, interests) are injected into every agent's system prompt — not just the itinerary agent. This means:
- FlightAgent considers budget when presenting options
- HotelAgent filters by tier
- BudgetAgent uses tier-specific cost matrices
- ItineraryAgent generates destination-specific plans with real places

---

## 📁 Project Structure

```
ai-travel-assistant/
├── agents.py          # Core: tools, agents, validation, CLI
├── app.py             # Streamlit web UI
├── requirements.txt   # Python dependencies
├── .env.example       # Environment variable template
└── README.md          # This file
```

---

## 🛣️ Future Roadmap

- [ ] Add ChromaDB vector store for destination knowledge (RAG)
- [ ] Multi-model support (switch between GPT-4, Claude, Mistral)
- [ ] Conversation memory across sessions
- [ ] Google Maps integration for route planning
- [ ] Price comparison across multiple booking APIs
- [ ] Export to PDF/calendar formats

---

## 🤝 Contributing

PRs welcome! Areas that need help:
- Adding more IATA code mappings
- Integrating additional hotel/flight APIs
- Building destination knowledge bases
- UI/UX improvements

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with ❤️ using AutoGen + OpenAI + Streamlit**

*From a 30-line script to a production-grade multi-agent system*

</div>
