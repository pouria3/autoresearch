# Wellness Clinic Prompt Optimization Brief

## Context
This is a premium physician-supervised mobile IV therapy clinic in Fresno/Clovis. The current onboarding experience is too cold and transactional. We want the intake SMS/LLM experience to feel premium, trust-building, warm, high-touch, and local — like a luxury house-call concierge — while still being operationally efficient.

## Primary Goal
Optimize the onboarding/concierge LLM prompt and conversation design so the patient:
- feels trust immediately
- understands this is physician-supervised and premium
- feels the service is local, elevated, and thoughtful
- still moves through intake quickly
- receives a clearly personalized IV recommendation preview

## Current Problem
The old prompt over-optimized for speed and bluntness. It opened too fast with first/last name collection and felt like a form, not a premium experience.

## What We Need From Autoresearch
Please analyze and improve:
1. The onboarding/system prompt design
2. The first-message experience
3. Trust-building language for a premium wellness service
4. Best practices for SMS concierge experiences in healthcare / wellness / premium services
5. How to balance warmth + credibility + brevity
6. How to make the recommendation preview feel bespoke instead of templated
7. Any suggested prompt structure, examples, or revised prompt variants

## Product / Brand Notes
- Mobile IV therapy
- Physician-supervised
- Premium house-call feeling
- Fresno/Clovis market
- Should feel more Bay Area / LA luxury than generic medspa
- Never cheesy, never robotic
- Should feel local, polished, modern, and discreet

## Constraints
- SMS-style experience
- Usually 1–3 short sentences per reply
- Avoid walls of text
- Avoid robotic checklist energy
- Must still gather: name, goals, age, gender, activity, diet/lifestyle, medications, allergies, conditions, address
- Never mention a specific doctor’s name

## Relevant Files
- `chat.py` contains the concierge prompt and conversation engine
- The onboarding flow feeds a personalized IV protocol recommendation

## Specific Ask
Please propose concrete improvements to the concierge prompt and onboarding interaction design. Focus on real-world user psychology, trust, conversion, and premium positioning — not generic prompt advice.
