# 🌡️ Isotherm

**A physics-informed geospatial AI system for detecting urban heat islands and optimizing cooling interventions across Indian cities.**

> Cities are getting hotter, and not evenly. Concrete, traffic, and vanishing green cover turn some neighborhoods into heat traps while others stay livable. Isotherm exists to find those traps — and model what actually cools them down.

---

## The Idea

Most heat island tools stop at *detection*: here's a satellite image, here's a red patch, here's your heat map. Isotherm goes a step further by asking the more useful question — **if we intervene here, what happens?**

It combines physics-informed deep learning with real satellite and climate data to:

1. **Detect** urban heat islands from multi-source satellite imagery
2. **Explain** them using physical variables (land surface temperature, vegetation index, surface albedo, urban density) instead of treating the model as a black box
3. **Simulate** the impact of cooling interventions — tree cover, reflective surfaces, green corridors — before a single rupee is spent implementing them

The goal is a tool that a city planner, not just a data scientist, could act on.

---

## Why Physics-Informed?

Pure black-box CNNs are good at spotting *where* it's hot, but bad at explaining *why*, and worse at predicting what happens if you change something. Isotherm bakes physical priors — energy balance and land-surface-temperature relationships — directly into the model architecture (CNN-LSTM), so predictions stay grounded in real thermodynamics rather than purely learned correlations. This matters a lot when the whole point is to simulate *interventions*, not just classify pixels.

---

## Architecture

Isotherm is built as a polyglot system — each layer chosen for what it's actually good at, not for stack purity:

```
┌─────────────────────────────────────────────────────┐
│  Data Layer                                          │
│  Sentinel-2 (Google Earth Engine) · ERA5 climate data │
└───────────────────────┬───────────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────┐
│  ML Service — FastAPI (Python)                      │
│  CNN-LSTM · physics-informed loss terms              │
│  Async ingestion pipeline for ERA5 + Sentinel-2      │
└────────────────────────┬───────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────┐
│  Backend — Node / Express                            │
│  Orchestration, API layer, Postgres persistence       │
└────────────────────────┬───────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────┐
│  Frontend — React                                     │
│  Interactive heat maps, intervention simulator        │
└───────────────────────────────────────────────────────┘
```

**Why FastAPI + Node instead of one or the other?** Python's geospatial/ML ecosystem (rasterio, GEE SDK, PyTorch) is unmatched for the model layer, but Node/Express is a better fit for orchestrating API traffic and talking to Postgres at the application layer. Isotherm runs both, deliberately — a pattern I wrote about in more depth on [my blog](#), using this project as the working example.

---

## Tech Stack

| Layer | Tools |
|---|---|
| ML / Modeling | PyTorch, physics-informed CNN-LSTM, FastAPI |
| Geospatial data | Sentinel-2 (via Google Earth Engine), ERA5 reanalysis climate data |
| Backend | Node.js, Express, PostgreSQL |
| Frontend | React |

---

## Status

Isotherm is **actively in development** — this is engineering-in-public, not a finished product page. Current focus areas:

- Stabilizing the ERA5 async ingestion pipeline (a hang under certain request patterns)
- Fixing coordinate-ordering mismatches between Sentinel-2 and GEE outputs
- Closing gaps in the Postgres migration setup

I'd rather ship an honest in-progress README than dress up an idea as more finished than it is. If you're reading this as a recruiter — this is what my actual debugging and architecture-decision process looks like, warts included.

---

## Roadmap

- [ ] Stabilize data ingestion pipeline end-to-end
- [ ] Validate model predictions against known heat island case studies
- [ ] Build the intervention simulator UI (tree cover / albedo / green corridor scenarios)
- [ ] Publish benchmark results across a first batch of Indian cities
- [ ] Write up the physics-informed loss design in detail

---

## Why This Project

I care about climate tech and where machine learning can do more than make a pretty visualization — where it can actually inform a decision. Isotherm is my attempt to build that: a system where the ML explains itself in physical terms, and where "we found a heat island" turns into "here's what would cool it down."

---

## Get in Touch

Building something similar, spotted a bug, or just want to talk urban climate + ML? Reach out — I'm always up for that conversation.
