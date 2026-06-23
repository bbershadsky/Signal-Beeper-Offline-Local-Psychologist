#!/usr/bin/env python3
"""Communication-style metrics with a developmental-psychology lens.

This is a heuristic, lexicon + pattern based analyzer. It is NOT a clinical
assessment and should not be treated as one. The goal is to surface signal
about communication habits — empathy markers, cognitive distortions, self vs
other balance, repair after rupture, emotional granularity, and attunement
when the other person is in distress — so the data owner can see concrete
areas worth attending to over time.

Conventions in this codebase:
    role == "assistant"  ->  the data owner's outgoing messages
    role == "user"       ->  the contact's incoming messages

All metrics about "you" therefore look at role=="assistant" messages only,
and "partner" metrics look at role=="user" messages.
"""

from __future__ import annotations

import re
import hashlib
from copy import deepcopy
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any


# ----------------------------- lexicons ---------------------------------------

POSITIVE_VALENCE = frozenset([
    "love", "loved", "loving", "happy", "glad", "great", "amazing", "wonderful",
    "awesome", "beautiful", "kind", "sweet", "thank", "thanks", "grateful",
    "appreciate", "appreciated", "excited", "proud", "calm", "peaceful", "hope",
    "hopeful", "joy", "joyful", "fun", "lovely", "perfect", "brilliant",
    "fantastic", "delighted", "pleased", "content", "satisfied", "comfortable",
    "safe", "supported", "yay", "stoked", "cherish", "cherished", "treasure",
])

NEGATIVE_VALENCE = frozenset([
    "hate", "hated", "hating", "sad", "angry", "mad", "furious", "upset",
    "hurt", "hurts", "hurting", "frustrated", "annoyed", "anxious", "worried",
    "scared", "afraid", "terrified", "depressed", "miserable", "awful",
    "terrible", "horrible", "painful", "lonely", "exhausted", "stressed",
    "overwhelmed", "disappointed", "ashamed", "guilty", "jealous", "bitter",
    "helpless", "hopeless", "broken", "tired", "sick", "resentful", "bothered",
    "drained", "empty", "numb", "regret", "regretted",
])

EMOTION_LEXICONS: dict[str, frozenset[str]] = {
    "joy": frozenset([
        "happy", "happiness", "joy", "joyful", "glad", "delighted", "thrilled",
        "excited", "fun", "pleased", "cheerful", "loving", "love", "loved",
        "stoked", "elated",
    ]),
    "sadness": frozenset([
        "sad", "sadness", "depressed", "miserable", "lonely", "lonesome",
        "grief", "heartbroken", "devastated", "hurt", "hurting", "broken",
        "crying", "weep", "weeping", "down", "blue",
    ]),
    "anger": frozenset([
        "angry", "anger", "mad", "furious", "rage", "raging", "livid", "irate",
        "pissed", "irritated", "annoyed", "frustrated", "resentful", "bitter",
    ]),
    "fear": frozenset([
        "afraid", "scared", "fear", "fearful", "terrified", "anxious",
        "anxiety", "worried", "nervous", "panic", "panicked", "panicking",
        "dread", "dreading",
    ]),
    "trust": frozenset([
        "trust", "trusted", "trusting", "trustworthy", "honest", "loyal",
        "reliable", "faithful", "believe", "rely",
    ]),
    "anticipation": frozenset([
        "hope", "hopeful", "expect", "expecting", "anticipate", "anticipating",
        "eager", "eagerly",
    ]),
    "disgust": frozenset([
        "disgust", "disgusted", "disgusting", "gross", "revolting", "repulsive",
        "nasty", "yuck",
    ]),
    "surprise": frozenset([
        "surprised", "surprising", "shocked", "shocking", "amazed",
        "astonished", "stunned", "wow", "whoa",
    ]),
}

ABSOLUTIST = frozenset([
    "always", "never", "everyone", "nobody", "everything", "nothing",
    "completely", "totally", "absolutely", "entirely", "anyone", "everybody",
])

SHOULD_WORDS = frozenset([
    "should", "shouldn't", "shouldnt", "must", "mustn't", "mustnt", "ought",
    "supposed",
])

LABELING = frozenset([
    "idiot", "idiots", "stupid", "dumb", "loser", "losers", "worthless",
    "pathetic", "useless", "moron", "morons", "trash", "scum",
])

CATASTROPHIC = frozenset([
    "disaster", "disastrous", "ruined", "doomed", "catastrophe",
    "catastrophic", "horrendous", "devastating", "apocalyptic", "nightmare",
])

REPAIR_WORDS = frozenset([
    "sorry", "apologize", "apologise", "apology", "forgive", "forgiveness",
])

CAUSAL_INSIGHT = frozenset([
    "because", "since", "realize", "realized", "realised", "understand",
    "understood", "reason", "reasons", "why",
])

PROFANITY = frozenset([
    "fuck", "fucking", "fucked", "fucker", "shit", "shitty", "damn", "asshole",
    "assholes", "bullshit", "dumbass", "bitch", "bastard", "bastards",
])

VULNERABILITY = frozenset([
    "feel", "feels", "felt", "feeling", "need", "needed", "needs", "miss",
    "missed", "misses", "afraid", "scared", "hurt", "hurting", "sad",
    "lonely", "ashamed", "embarrassed", "worried", "anxious", "overwhelmed",
    "confused", "uncertain", "unsure", "insecure", "tender", "vulnerable",
    "hope", "hopeful", "care", "cared", "cares",
])

BOUNDARY_WORDS = frozenset([
    "boundary", "boundaries", "prefer", "rather", "limit", "limits",
    "comfortable", "uncomfortable", "okay", "ok", "consent", "space",
    "pause", "stop", "later", "tonight", "tomorrow",
])

GRATITUDE_WORDS = frozenset([
    "thank", "thanks", "grateful", "gratitude", "appreciate", "appreciated",
    "appreciating",
])

AGENCY_WORDS = frozenset([
    "choose", "choosing", "choice", "can", "will", "plan", "planning",
    "decide", "decided", "deciding", "practice", "practicing", "try",
    "trying", "learn", "learning", "build", "building", "focus", "adjust",
    "improve", "improving", "repair", "respond",
])

ACCEPTANCE_WORDS = frozenset([
    "accept", "accepted", "accepting", "acceptance", "allow", "allowed",
    "allowing", "let", "letting", "release", "released", "releasing",
    "okay", "ok", "fine", "adapt", "adapted", "adapting",
])

CONTROL_WORDS = frozenset([
    "control", "controlled", "controlling", "force", "forced", "forcing",
    "make", "made", "makes", "have", "has", "had", "need",
])

SELF_SINGULAR = frozenset([
    "i", "i'm", "i've", "i'd", "i'll", "me", "my", "mine", "myself",
])
SELF_PLURAL = frozenset([
    "we", "we're", "we've", "we'd", "we'll", "us", "our", "ours", "ourselves",
])
OTHER_PRONOUNS = frozenset([
    "you", "you're", "you've", "you'd", "you'll", "your", "yours", "yourself",
    "yourselves",
])


def _re(*patterns: str) -> list[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


EMPATHY_PATTERNS = _re(
    # Formal validations.
    r"\bthat makes sense\b",
    r"\bi understand\b",
    r"\bi hear (?:you|that|ya)\b",
    r"\bi get (?:that|it|why|how|where you'?re|you)\b",
    r"\bi can see why\b",
    r"\bthat sounds (?:hard|tough|rough|painful|frustrating|exhausting|awful|scary|stressful|like a lot|overwhelming|annoying|stressful|terrible|brutal|shitty|crappy|amazing|awesome|great|fun|exciting|nice)\b",
    r"\bit sounds like\b",
    r"\byou must (?:feel|be feeling|have felt|have been)\b",
    r"\bi'?m (?:so |really |truly )?sorry (?:that|you|to hear)\b",
    r"\bthat'?s (?:so |really )?(?:hard|tough|rough|painful|unfair|awful|a lot|brutal|shitty|crappy|stressful|exhausting|frustrating|amazing|awesome|exciting|wonderful|great)\b",
    r"\bmust be (?:hard|tough|rough|painful|exhausting|frustrating|nice|amazing)\b",
    r"\bi feel for you\b",
    r"\bsending (?:you )?(?:love|hugs|good vibes|strength|positive)\b",
    r"\b(?:i'?m|im) here for you\b",
    r"\bthank you for (?:sharing|telling|trusting)\b",

    # Colloquial validations / sympathetic acknowledgments common in chat.
    r"\bfor sure\b",
    r"\b(?:totally|completely) (?:get|understand|hear|fair)\b",
    r"\bmakes (?:total |perfect |complete )?sense\b",
    r"\b(?:that'?s|thats) fair\b",
    r"\b(?:yeah|yep|right) (?:that'?s|thats|it'?s|its|i)\b",
    r"\boh no\b",
    r"\boh man\b",
    r"\b(?:oof|yikes|ouch|aw|aww|awww|damn that)\b",
    r"\b(?:that|it) sucks\b",
    r"\b(?:wow|damn|holy)\s*(?:that'?s|thats|yeah)?\b",
    r"\bgood for you\b",
    r"\bproud of you\b",
    r"\bi (?:love|appreciate) (?:that|hearing|when)\b",
    r"\bvalid\b",
    r"\bfeel (?:that|ya|you)\b",
)

REPAIR_PATTERNS = _re(
    r"\bmy bad\b",
    r"\bmy fault\b",
    r"\bdidn'?t mean\b",
    r"\bdidn'?t intend\b",
    r"\bi was wrong\b",
    r"\bi messed up\b",
    r"\bi screwed up\b",
    r"\bi shouldn'?t have\b",
    r"\bi take (?:that|it) back\b",
)

HEDGING_PATTERNS = _re(
    r"\bi (?:think|guess|suppose|reckon)\b",
    r"\bmaybe\b",
    r"\bperhaps\b",
    r"\bkind of\b",
    r"\bsort of\b",
    r"\bkinda\b",
    r"\bsorta\b",
    r"\bpossibly\b",
    r"\bprobably\b",
)

CURIOSITY_PATTERNS = _re(
    r"\bhow (?:are|do|did|was|were|is) you\b",
    r"\bwhat (?:do|did|are|were|is) you\b",
    r"\bhow'?s (?:it|that|things)\b",
    r"\btell me (?:about|more)\b",
    r"\bwhy do you\b",
    r"\bwhat do you (?:think|feel)\b",
)

SUPPORTIVE_QUESTION_PATTERNS = _re(
    r"\bwhat happened\b",
    r"\bwhat'?s going on\b",
    r"\bwhat do you need\b",
    r"\bwhat would help\b",
    r"\bhow can i help\b",
    r"\bhow can i support\b",
    r"\bdo you want to talk\b",
    r"\bwant to talk about (?:it|this|what happened)\b",
    r"\bdo you want me to (?:call|come|listen|stay)\b",
)

ANTICIPATION_PATTERN = re.compile(r"\blooking forward\b", re.IGNORECASE)

REFLECTION_WORDS = frozenset([
    "realized", "realise", "realised", "realizing", "realising", "learned",
    "learnt", "learning", "taught me", "next time", "working on", "i'm trying",
    "used to", "insight", "pattern", "notice that", "aware that", "i notice",
    "i see now", "i understand now", "lesson", "i've been", "i will try",
    "i'm going to", "from now on", "i've noticed", "i realize", "i realised",
    "i'm starting to", "what i learned", "the pattern is", "i see the pattern",
])

HUMOR_TYPES = {
    "playful": {"lol", "haha", "lmao", "xd", "funny", "joke", "silly", "playful", "teasing", "meme"},
    "self_deprecating": {"my bad", "i'm dumb", "i suck at", "i'm terrible", "clumsy me", "my fault", "i messed up"},
    "affiliative": {"we", "us", "together", "both", "same", "relatable", "you know", "right?"},
    "aggressive": {"idiot", "stupid", "dumb", "loser", "pathetic", "you suck", "wtf is wrong with you"},
}

VALUES_CLUSTERS = {
    "autonomy": {"independent", "freedom", "choice", "decide", "control", "my own", "boundaries", "space"},
    "mastery": {"learn", "improve", "skill", "better", "practice", "master", "expert", "level up"},
    "connection": {"understand", "feel", "hear", "together", "us", "we", "support", "care", "love"},
    "contribution": {"help", "give", "build", "create", "make", "impact", "useful", "value"},
    "curiosity": {"why", "how", "interesting", "explore", "question", "wonder", "curious"},
    "integrity": {"honest", "truth", "authentic", "align", "consistent", "principle"},
    "play": {"fun", "play", "laugh", "joke", "silly", "haha", "lol", "enjoy"},
    "growth": {"grow", "evolve", "change", "develop", "become", "transform"},
}

BOUNDARY_PATTERNS = _re(
    r"\bi (?:can'?t|cannot|won'?t)\b",
    r"\bi need (?:some |a little |more )?(?:space|time|room|a break)\b",
    r"\bi'?m not (?:comfortable|available|able)\b",
    r"\bnot okay with\b",
    r"\bcan we (?:pause|come back|talk later)\b",
    r"\bi would prefer\b",
)

SOLUTIONING_PATTERNS = _re(
    r"\byou should\b",
    r"\byou need to\b",
    r"\byou have to\b",
    r"\bjust (?:do|try|stop|start|tell|ask|go|make)\b",
    r"\bwhy don'?t you\b",
    r"\btry to\b",
    r"\bthe solution is\b",
)

DEFENSIVE_PATTERNS = _re(
    r"\bnot my fault\b",
    r"\bi didn'?t do anything\b",
    r"\bthat'?s not what i (?:said|meant)\b",
    r"\byou'?re overreacting\b",
    r"\bcalm down\b",
    r"\bwhatever\b",
    r"\bi was just\b",
)

ACCEPTANCE_PATTERNS = _re(
    r"\bit is what it is\b",
    r"\bwe'?ll see\b",
    r"\bi can live with\b",
    r"\bi can work with\b",
    r"\bout of my control\b",
    r"\bcan'?t control\b",
)

COMMITMENT_PATTERNS = _re(
    r"\bi (?:will|can|plan to|intend to|am going to)\b",
    r"\blet'?s\b",
    r"\bi'?ll (?:send|share|call|do|try|follow up|check)\b",
    r"\bnext (?:time|step)\b",
    r"\bby (?:tomorrow|tonight|this week|next week)\b",
)

CHECKIN_PATTERNS = _re(
    r"\bjust checking in\b",
    r"\bhow are you now\b",
    r"\bhow did it go\b",
    r"\bdid (?:that|it) help\b",
    r"\bfollow(?:ing)? up\b",
    r"\bany update\b",
)

PERMISSION_PATTERNS = _re(
    r"\bdo you want (?:advice|help|my opinion)\b",
    r"\bcan i (?:share|offer|suggest)\b",
    r"\bwould it help if\b",
    r"\bare you open to\b",
)

SHADOW_PATTERNS = {
    "control": _re(r"\bcontrol(?:ling)?\b", r"\bmanipulat(?:e|ive|ing)\b"),
    "avoidance": _re(r"\bghost(?:ing|ed)?\b", r"\bavoid(?:ing|ed)?\b", r"\bignore(?:d|s)?\b"),
    "rigidity": _re(r"\bstubborn\b", r"\brigid\b", r"\bclosed[- ]?minded\b"),
    "judgment": _re(r"\bjudg(?:e|mental)\b", r"\bhypocrit(?:e|ical)\b"),
}

PROJECTION_JUDGMENTS = frozenset([
    "greedy", "lazy", "narcissistic", "selfish", "fake", "toxic", "entitled",
    "manipulative", "controlling", "immature", "insecure", "jealous", "arrogant",
    "dishonest", "hypocrite", "hypocritical", "cruel", "weak", "needy",
])

PERSONA_WORDS = frozenset([
    "professional", "appropriate", "respectfully", "regards", "sincerely",
    "acceptable", "presentable", "perform", "performance", "image", "reputation",
    "status", "impression", "polished", "proper", "should", "must",
])

AUTHENTIC_SELF_WORDS = frozenset([
    "honest", "honestly", "truth", "truthfully", "authentic", "real", "genuine",
    "actually", "vulnerable", "afraid", "need", "feel", "felt", "want", "value",
])

PURPOSE_WORDS = frozenset([
    "purpose", "meaning", "meaningful", "matter", "matters", "responsibility",
    "responsible", "serve", "service", "contribute", "contribution", "mission",
    "calling", "create", "build", "legacy", "endure", "worthwhile", "values",
])

PLEASURE_WORDS = frozenset([
    "happy", "happiness", "fun", "pleasure", "comfortable", "easy", "enjoy",
    "enjoyment", "excited", "good", "better", "relax", "escape", "dopamine",
])

EXTERNAL_CONTROL_WORDS = frozenset([
    "outcome", "outcomes", "reputation", "approval", "opinion", "opinions",
    "past", "history", "timing", "luck", "fate", "result", "results", "weather",
    "traffic", "algorithm", "market", "they", "them", "their",
])

INTERNAL_CONTROL_WORDS = frozenset([
    "judgment", "judgement", "choice", "choose", "chose", "response", "respond",
    "action", "actions", "effort", "practice", "impulse", "desire", "discipline",
    "tone", "honesty", "attention", "focus", "boundary", "repair",
])

CERTAINTY_WORDS = frozenset([
    "obvious", "clearly", "definitely", "certainly", "undeniable", "always",
    "never", "everyone", "nobody", "fact", "facts", "literally",
])

HUMILITY_WORDS = frozenset([
    "maybe", "perhaps", "possibly", "seems", "likely", "perspective", "guess",
    "assumption", "assume", "could", "might", "may", "unsure", "uncertain",
])

PROJECTION_PATTERNS = _re(
    r"\b(?:you|they|he|she|people)\s+(?:are|is|were|was|seem|seems|sound|sounds)\s+(?:so\s+|really\s+|very\s+)?(?:greedy|lazy|narcissistic|selfish|fake|toxic|entitled|manipulative|controlling|immature|insecure|jealous|arrogant|dishonest|hypocritical|cruel|weak|needy)\b",
    r"\b(?:what|such)\s+a\s+(?:greedy|lazy|narcissistic|selfish|fake|toxic|entitled|manipulative|controlling|immature|insecure|jealous|arrogant|dishonest|hypocritical|cruel|weak|needy)\b",
)

INDIVIDUATION_PATTERNS = _re(
    r"\bi (?:can|could) be both\b",
    r"\bboth things (?:can|could) be true\b",
    r"\bpart of me\b.*\bpart of me\b",
    r"\bi'?m learning to accept\b",
    r"\bi can hold\b.*\band\b",
    r"\bnot either/or\b",
    r"\bmore complicated than\b",
)

AUTHENTIC_CONNECTION_PATTERNS = _re(
    r"\bi feel close to you\b",
    r"\bi feel seen\b",
    r"\bthank you for seeing\b",
    r"\bthis feels real\b",
    r"\bi can be honest with you\b",
    r"\bi trust you with\b",
    r"\bi feel understood\b",
)

VICTIMHOOD_PATTERNS = _re(
    r"\bi (?:had to|have to)\b",
    r"\b(?:they|you|he|she) made me\b",
    r"\bi had no choice\b",
    r"\bthere'?s nothing i can do\b",
    r"\bit'?s not up to me\b",
    r"\bi can'?t help it\b",
)

RESPONSIBILITY_PATTERNS = _re(
    r"\bi chose\b",
    r"\bi choose\b",
    r"\bmy response (?:was|is|will be)\b",
    r"\bmy part\b",
    r"\bi'?m responsible for\b",
    r"\bi can decide\b",
    r"\bi will own\b",
)

AMOR_FATI_PATTERNS = _re(
    r"\bi (?:will|can) use this\b",
    r"\bthis is exactly what i needed\b",
    r"\bturn (?:this|it) into\b",
    r"\bmake this useful\b",
    r"\blove (?:my|this) fate\b",
    r"\bobstacle.*(?:fuel|path|way)\b",
)

NEGATIVE_VISUALIZATION_PATTERNS = _re(
    r"\bif .+ happens,? i (?:will|can)\b",
    r"\bif .+ goes wrong,? i (?:will|can)\b",
    r"\bworst case\b.*\bi (?:will|can|would)\b",
    r"\bcontingency plan\b",
    r"\bprepare(?:d)? for\b.*\bwithout\b",
)

APORIA_PATTERNS = _re(
    r"\bi'?m rethinking\b",
    r"\bi used to believe\b.*\bbut\b",
    r"\bi'?m not sure anymore\b",
    r"\bwhat if my assumption\b",
    r"\bmaybe i was wrong\b",
    r"\bi don'?t know what i thought\b",
)

EPISTEMIC_HUMILITY_PATTERNS = _re(
    r"\bi could be wrong\b",
    r"\bfrom my perspective\b",
    r"\bit seems (?:like|that)\b",
    r"\bi might be missing\b",
    r"\bmy assumption\b",
    r"\bnot certain\b",
)

VENTRAL_VAGAL_WORDS = frozenset([
    "safe", "warm", "warmth", "connected", "connection", "close", "calm",
    "grounded", "steady", "relaxed", "soft", "gentle", "together", "trust",
    "support", "supported", "care", "caring", "welcome", "peaceful",
])

SYMPATHETIC_WORDS = frozenset([
    "urgent", "now", "hurry", "rush", "rushing", "fight", "fighting", "panic",
    "panicked", "attack", "attacked", "blame", "fault", "pressure", "stressed",
    "overwhelmed", "frantic", "triggered", "threat", "threatened",
])

DORSAL_VAGAL_WORDS = frozenset([
    "numb", "empty", "shutdown", "shut", "frozen", "freeze", "collapsed",
    "collapse", "checked out", "hopeless", "helpless", "disconnected",
    "withdraw", "withdrawn", "drained", "exhausted", "blank", "nothing",
])

SENSORY_WORDS = frozenset([
    "body", "breath", "breathing", "chest", "stomach", "heart", "warm",
    "cold", "tight", "soft", "heavy", "light", "tingle", "sensation",
    "sensations", "notice", "noticing",
])

PARTS_WORDS = frozenset([
    "part", "parts", "side", "inner", "critic", "protector", "manager",
    "firefighter", "exile", "child", "younger", "voice",
])

SELF_ENERGY_WORDS = frozenset([
    "curious", "compassion", "compassionate", "kind", "kindness", "gentle",
    "understand", "listen", "listening", "care", "scared", "need", "needs",
])

PROTECTOR_MANAGER_WORDS = frozenset([
    "perfect", "perfectionist", "control", "plan", "organize", "responsible",
    "productive", "efficient", "perform", "prove", "manage", "manager",
])

FIREFIGHTER_WORDS = frozenset([
    "rage", "explode", "escape", "distract", "numb", "impulsive", "impulse",
    "binge", "avoid", "scroll", "drink", "shut down", "lash",
])

EXILE_WORDS = frozenset([
    "child", "younger", "abandoned", "alone", "unlovable", "ashamed", "shame",
    "hurt", "scared", "rejected", "small", "wounded",
])

METTA_WORDS = frozenset([
    "well", "peace", "peaceful", "ease", "kindness", "compassion", "blessing",
    "bless", "goodwill", "love", "safe", "happy",
])

VIPASSANA_WORDS = frozenset([
    "notice", "noticing", "observe", "observing", "arising", "passing",
    "sensation", "sensations", "body", "breath", "thought", "thoughts",
    "without reacting", "without judgment",
])

EQUANIMITY_WORDS = frozenset([
    "balanced", "steady", "equanimity", "even", "allow", "allowing",
    "accept", "accepting", "neutral", "neither", "both", "okay",
])

WU_WEI_WORDS = frozenset([
    "flow", "flowed", "natural", "naturally", "ease", "effortless",
    "effortlessly", "without forcing", "let", "letting", "allow", "allowing",
])

STRIVING_WORDS = frozenset([
    "force", "forcing", "push", "pushed", "grind", "grinding", "strive",
    "striving", "hustle", "pressure", "prove", "control",
])

FLOW_WORDS = frozenset([
    "absorbed", "immersed", "immersion", "flow", "focused", "locked in",
    "lost track", "challenged", "skill", "mastery", "process", "practice",
])

AUTOTELIC_WORDS = frozenset([
    "for its own sake", "pure joy", "process", "craft", "play", "curiosity",
    "love doing", "intrinsic", "meaningful", "enjoy",
])

ACT_DEFUSION_PATTERNS = _re(
    r"\bi'?m noticing (?:the )?(?:thought|story)\b",
    r"\bmy mind is (?:saying|telling me)\b",
    r"\bi'?m having the thought\b",
    r"\bthat'?s a thought\b",
)

ACT_VALUES_ACTION_PATTERNS = _re(
    r"\bbecause (?:this|it|that) matters\b",
    r"\bi choose to\b",
    r"\bin service of\b",
    r"\baligned with my values\b",
    r"\bwhat matters is\b",
)

AVOIDANCE_FUSION_PATTERNS = _re(
    r"\bi can'?t handle\b",
    r"\bi am (?:broken|bad|a failure|hopeless)\b",
    r"\bi'?m just (?:bad|broken|hopeless)\b",
    r"\bthere'?s no point\b",
)

DBT_ASSERT_REQUEST_PATTERNS = _re(
    r"\bi (?:would like|want|need|prefer) (?:you|us|to)\b",
    r"\bcan you please\b",
    r"\bwould you be willing\b",
    r"\bmy request is\b",
)

DBT_REGULATION_PATTERNS = _re(
    r"\bi need to pause\b",
    r"\blet me take a breath\b",
    r"\bi'?m going to step back\b",
    r"\bi need a minute\b",
    r"\bwhen i'?m calmer\b",
)

MI_CHANGE_TALK_PATTERNS = _re(
    r"\bi want to\b",
    r"\bi can\b",
    r"\bi need to\b",
    r"\bi have to\b",
    r"\bi will\b",
    r"\bi'?m ready to\b",
    r"\breason (?:is|to)\b",
)

MI_SUSTAIN_TALK_PATTERNS = _re(
    r"\bi can'?t\b",
    r"\bi don'?t want to\b",
    r"\bit'?s too hard\b",
    r"\bnothing will change\b",
    r"\bwhy bother\b",
)

NVC_OBSERVATION_PATTERNS = _re(
    r"\bwhen i (?:saw|heard|noticed)\b",
    r"\bthe observable fact\b",
    r"\bwhat happened was\b",
)

NVC_NEED_REQUEST_PATTERNS = _re(
    r"\bi feel\b.*\bi need\b",
    r"\bi need\b.*\bwould you\b",
    r"\bwould you be willing\b",
    r"\bmy need is\b",
)

GROWTH_MINDSET_PATTERNS = _re(
    r"\bnot yet\b",
    r"\bi can learn\b",
    r"\bi'?m practicing\b",
    r"\bwith practice\b",
    r"\bnext time i can\b",
)

FIXED_MINDSET_PATTERNS = _re(
    r"\bi'?m just bad at\b",
    r"\bi'?ll never\b",
    r"\bi can never\b",
    r"\bthat'?s just who i am\b",
)

SELF_COMPASSION_PATTERNS = _re(
    r"\bi can be kind to myself\b",
    r"\bthat part of me is scared\b",
    r"\bit makes sense i\b",
    r"\bi'?m human\b",
    r"\bcommon humanity\b",
)

SELF_CRITICISM_PATTERNS = _re(
    r"\bi hate myself\b",
    r"\bi'?m (?:stupid|pathetic|worthless|trash)\b",
    r"\bwhat'?s wrong with me\b",
    r"\bi should be over this\b",
)

WORD_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
REDACTION_TOKEN_RE = re.compile(r"\[[A-Z][A-Z_]*(?:_[0-9a-f]+)?\]")
QUOTE_ATTRIBUTION_RE = re.compile(
    r"\b(?:he|she|they|you|i|we|someone|people|my\s+\w+)\s+"
    r"(?:said|says|told|texted|wrote|replied|asked)\b",
    re.IGNORECASE,
)
QUOTED_SPAN_RE = re.compile(r"(['\"])(?:(?=(\\?))\2.)*?\1")
BLOCK_QUOTE_RE = re.compile(r"(?m)^\s*>.*$")
NEGATION_WORDS = frozenset({
    "not", "never", "no", "don't", "dont", "didn't", "didnt", "isn't", "isnt",
    "wasn't", "wasnt", "aren't", "arent", "can't", "cant", "cannot", "won't",
    "wont", "without", "hardly",
})
NEGATION_SCOPE_BREAKERS = frozenset({"but", "just", "though", "however", "except", "rather"})
METRIC_SCHEMA_VERSION = "2026-06-23.1"
LEXICON_VERSION = "2026-06-23.1"
CONTACT_HASH_SALT = "psych_metrics_contact_v1"
DISTRESS_BURST_MS = 30 * 60 * 1000  # partner distress msgs within 30 min = one episode

DISTRESS_PATTERNS = _re(
    r"\bi'?m not okay\b",
    r"\bi am not okay\b",
    r"\bi can'?t (?:cope|handle|deal|sleep|breathe)\b",
    r"\bi feel (?:awful|terrible|horrible|lost|alone|overwhelmed|hopeless|helpless|scared|unsafe)\b",
    r"\bi'?m (?:so |really |very )?(?:overwhelmed|stressed|anxious|depressed|miserable|exhausted|scared|upset)\b",
    r"\b(?:having|had) (?:a )?(?:hard|rough|bad|awful|terrible) (?:day|time|night|week)\b",
    r"\bpanic attack\b",
    r"\bfalling apart\b",
    r"\bburn(?:ed|t) out\b",
    r"\bstressed out\b",
    r"\bneed help\b",
    r"\bi don'?t know what to do\b",
    r"\bi can'?t take (?:it|this)(?: anymore)?\b",
)

LOCAL_PRACTICE_METRIC_KEYS = (
    "ventral_vagal", "sympathetic", "dorsal_vagal", "sensory_awareness", "short_burst",
    "parts_language", "self_energy", "protector_manager", "firefighter", "exile",
    "metta", "vipassana", "equanimity", "wu_wei", "striving", "flow_state", "autotelic",
    "act_defusion", "act_values_action", "avoidance_fusion",
    "sdt_autonomy", "sdt_competence", "sdt_relatedness",
    "perma_positive", "perma_engagement", "perma_relationships", "perma_meaning", "perma_accomplishment",
    "dbt_assert_request", "dbt_give", "dbt_fast", "dbt_regulation",
    "mi_change_talk", "mi_sustain_talk",
    "nvc_observation", "nvc_need_request", "nvc_blame_eval",
    "growth_mindset", "fixed_mindset", "self_compassion", "self_criticism",
)


# ----------------------------- per-message scoring ----------------------------

def _strip_attributed_quotes(text: str) -> tuple[str, int]:
    """Drop quoted/forwarded spans when the message explicitly attributes them."""
    without_blocks, block_count = BLOCK_QUOTE_RE.subn(" ", text)
    if not QUOTE_ATTRIBUTION_RE.search(without_blocks):
        return without_blocks, block_count
    stripped, quoted_count = QUOTED_SPAN_RE.subn(" ", without_blocks)
    return stripped, block_count + quoted_count


def _is_negated(tokens: list[str], idx: int, window: int = 3) -> bool:
    start = max(0, idx - window)
    for i in range(idx - 1, start - 1, -1):
        if tokens[i] in NEGATION_SCOPE_BREAKERS:
            return False
        if tokens[i] in NEGATION_WORDS:
            return True
    return False


def _word_hits(tokens: list[str], lex: frozenset[str], *, ignore_negated: bool = False) -> int:
    return sum(
        1
        for idx, token in enumerate(tokens)
        if token in lex and not (ignore_negated and _is_negated(tokens, idx))
    )


_TERM_PATTERN_CACHE: dict[str, re.Pattern] = {}


def _is_single_token_term(term: str) -> bool:
    return bool(WORD_RE.fullmatch(term))


def _term_pattern(term: str) -> re.Pattern:
    cached = _TERM_PATTERN_CACHE.get(term)
    if cached is None:
        cached = re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])")
        _TERM_PATTERN_CACHE[term] = cached
    return cached


def _tokens_before_index(text_lower: str, char_index: int, *, window: int = 60) -> list[str]:
    prefix = text_lower[max(0, char_index - window):char_index]
    return WORD_RE.findall(prefix)


def _phrase_negated(text_lower: str, match_start: int, *, window_tokens: int = 4) -> bool:
    prefix_tokens = _tokens_before_index(text_lower, match_start)
    if not prefix_tokens:
        return False
    for idx in range(len(prefix_tokens) - 1, max(-1, len(prefix_tokens) - window_tokens - 1), -1):
        if prefix_tokens[idx] in NEGATION_SCOPE_BREAKERS:
            return False
        if prefix_tokens[idx] in NEGATION_WORDS:
            return True
    return False


def _phrase_hits(
    text_lower: str,
    phrase: str,
    *,
    ignore_negated: bool = False,
) -> int:
    pattern = _term_pattern(phrase)
    if not ignore_negated:
        return len(pattern.findall(text_lower))
    return sum(
        1
        for match in pattern.finditer(text_lower)
        if not _phrase_negated(text_lower, match.start())
    )


def _term_hits(
    text_lower: str,
    tokens: list[str],
    terms: frozenset[str] | set[str],
    *,
    ignore_negated: bool = False,
) -> int:
    single_terms = frozenset(t for t in terms if _is_single_token_term(t))
    phrase_terms = [t for t in terms if t not in single_terms]
    count = _word_hits(tokens, single_terms, ignore_negated=ignore_negated)
    for term in phrase_terms:
        count += _phrase_hits(text_lower, term, ignore_negated=ignore_negated)
    return count


def _pattern_hits(
    patterns: list[re.Pattern],
    text_lower: str,
    *,
    ignore_negated: bool = False,
) -> int:
    count = 0
    for pattern in patterns:
        match = pattern.search(text_lower)
        if not match:
            continue
        if ignore_negated and _phrase_negated(text_lower, match.start()):
            continue
        count += 1
    return count


def _is_distress_score(s: dict[str, Any]) -> bool:
    distress_phrases = s.get("distress_phrases", 0)
    negative = s.get("negative", 0)
    if distress_phrases > 0:
        return True
    if negative <= 0:
        return False
    positive = s.get("positive", 0)
    if positive > negative:
        return False
    if negative >= 2:
        return True
    emotions = s.get("emotions", {})
    personal_negative_emotion = any(
        emotions.get(cat, 0) > 0 for cat in ("sadness", "anger", "fear")
    )
    # Single negative words are noisy ("this is annoying"). Count them as
    # distress only when framed as the speaker's own vulnerable state.
    return bool(
        s.get("self_singular", 0) > 0
        and (s.get("vulnerability", 0) > 0 or personal_negative_emotion)
    )


def _attunement_components(s: dict[str, Any]) -> dict[str, int]:
    return {
        "empathy": int(s.get("empathy", 0) > 0),
        "repair": int(s.get("repair", 0) > 0),
        "curiosity": int(s.get("curiosity", 0) > 0 or s.get("supportive_questions", 0) > 0),
        "permission": int(s.get("permissioning", 0) > 0),
        "gratitude": int(s.get("gratitude", 0) > 0),
    }


def _is_attuned_response(s: dict[str, Any]) -> bool:
    components = _attunement_components(s)
    return any(components.values())


def _anti_attunement_components(s: dict[str, Any]) -> dict[str, int]:
    return {
        "defensiveness": int(s.get("defensiveness", 0) > 0),
        "solutioning": int(s.get("solutioning", 0) > 0),
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _ordered_messages(messages: list[dict]) -> list[dict]:
    indexed = list(enumerate(messages or []))
    if all(_safe_ts(m.get("timestamp")) is not None for _, m in indexed):
        indexed.sort(key=lambda item: (_safe_ts(item[1].get("timestamp")) or 0, item[0]))
    return [m for _, m in indexed]


def score_message(text: str) -> dict[str, Any]:
    if not text:
        text = ""
    text_for_scoring, quoted_spans_removed = _strip_attributed_quotes(text)
    redaction_count = len(REDACTION_TOKEN_RE.findall(text_for_scoring))
    cleaned = REDACTION_TOKEN_RE.sub(" ", text_for_scoring)
    cleaned_lower = cleaned.lower()
    tokens = WORD_RE.findall(cleaned_lower)

    def hits(lex: frozenset[str], *, ignore_negated: bool = False) -> int:
        return _term_hits(cleaned_lower, tokens, lex, ignore_negated=ignore_negated)

    emotions = {cat: hits(lex, ignore_negated=True) for cat, lex in EMOTION_LEXICONS.items()}
    if ANTICIPATION_PATTERN.search(cleaned_lower):
        emotions["anticipation"] += 1

    distinct_emotion_words = {
        token
        for idx, token in enumerate(tokens)
        for cat_lex in EMOTION_LEXICONS.values()
        if token in cat_lex and not _is_negated(tokens, idx)
    }
    caps_tokens = [w for w in re.findall(r"\b[A-Z]{3,}\b", cleaned) if w not in {"LOL", "OMG"}]
    short_sentence_count = sum(
        1 for seg in re.split(r"[.!?]+", cleaned) if 0 < len(WORD_RE.findall(seg.lower())) <= 4
    )

    score = {
        "word_count": len(tokens),
        "char_count": len(text),
        "redaction_tokens": redaction_count,
        "quoted_spans_removed": quoted_spans_removed,
        "questions": text.count("?"),
        "exclamations": text.count("!"),
        "positive": hits(POSITIVE_VALENCE, ignore_negated=True),
        "negative": hits(NEGATIVE_VALENCE, ignore_negated=True),
        "self_singular": hits(SELF_SINGULAR),
        "self_plural": hits(SELF_PLURAL),
        "other_pronouns": hits(OTHER_PRONOUNS),
        "absolutist": hits(ABSOLUTIST, ignore_negated=True),
        "shoulds": hits(SHOULD_WORDS, ignore_negated=True),
        "labeling": hits(LABELING, ignore_negated=True),
        "catastrophic": hits(CATASTROPHIC, ignore_negated=True),
        "repair_words": hits(REPAIR_WORDS),
        "causal": hits(CAUSAL_INSIGHT),
        "profanity": hits(PROFANITY),
        "vulnerability": hits(VULNERABILITY),
        "boundary_words": hits(BOUNDARY_WORDS),
        "gratitude": hits(GRATITUDE_WORDS),
        "agency": hits(AGENCY_WORDS),
        "acceptance_words": hits(ACCEPTANCE_WORDS),
        "control_words": hits(CONTROL_WORDS),
        "empathy": _pattern_hits(EMPATHY_PATTERNS, cleaned_lower),
        "repair_phrases": _pattern_hits(REPAIR_PATTERNS, cleaned_lower),
        "hedging": _pattern_hits(HEDGING_PATTERNS, cleaned_lower),
        "curiosity": _pattern_hits(CURIOSITY_PATTERNS, cleaned_lower),
        "supportive_questions": _pattern_hits(SUPPORTIVE_QUESTION_PATTERNS, cleaned_lower),
        "boundary_phrases": _pattern_hits(BOUNDARY_PATTERNS, cleaned_lower),
        "solutioning": _pattern_hits(SOLUTIONING_PATTERNS, cleaned_lower, ignore_negated=True),
        "defensiveness": _pattern_hits(DEFENSIVE_PATTERNS, cleaned_lower, ignore_negated=True),
        "acceptance_phrases": _pattern_hits(ACCEPTANCE_PATTERNS, cleaned_lower),
        "commitments": _pattern_hits(COMMITMENT_PATTERNS, cleaned_lower),
        "checkins": _pattern_hits(CHECKIN_PATTERNS, cleaned_lower),
        "permissioning": _pattern_hits(PERMISSION_PATTERNS, cleaned_lower),
        "distress_phrases": _pattern_hits(DISTRESS_PATTERNS, cleaned_lower),
        "projection_judgment": (
            hits(PROJECTION_JUDGMENTS)
            + _pattern_hits(PROJECTION_PATTERNS, cleaned_lower)
        ),
        "persona": hits(PERSONA_WORDS),
        "authentic_self": hits(AUTHENTIC_SELF_WORDS),
        "individuation": _pattern_hits(INDIVIDUATION_PATTERNS, cleaned_lower),
        "purpose": hits(PURPOSE_WORDS),
        "pleasure": hits(PLEASURE_WORDS),
        "authentic_connection": _pattern_hits(AUTHENTIC_CONNECTION_PATTERNS, cleaned_lower),
        "victimhood": _pattern_hits(VICTIMHOOD_PATTERNS, cleaned_lower),
        "responsibility": _pattern_hits(RESPONSIBILITY_PATTERNS, cleaned_lower),
        "external_control": hits(EXTERNAL_CONTROL_WORDS),
        "internal_control": hits(INTERNAL_CONTROL_WORDS),
        "amor_fati": _pattern_hits(AMOR_FATI_PATTERNS, cleaned_lower),
        "negative_visualization": _pattern_hits(NEGATIVE_VISUALIZATION_PATTERNS, cleaned_lower),
        "aporia": _pattern_hits(APORIA_PATTERNS, cleaned_lower),
        "epistemic_humility": (
            hits(HUMILITY_WORDS)
            + _pattern_hits(EPISTEMIC_HUMILITY_PATTERNS, cleaned_lower)
        ),
        "certainty": hits(CERTAINTY_WORDS),
        "ventral_vagal": (
            hits(VENTRAL_VAGAL_WORDS)
            + hits(SELF_PLURAL)
            + _pattern_hits(EMPATHY_PATTERNS, cleaned_lower)
        ),
        "sympathetic": (
            hits(SYMPATHETIC_WORDS)
            + len(caps_tokens)
            + (1 if text.count("!") >= 2 else 0)
            + _pattern_hits(DEFENSIVE_PATTERNS, cleaned_lower, ignore_negated=True)
        ),
        "dorsal_vagal": (
            hits(DORSAL_VAGAL_WORDS, ignore_negated=True)
            + (1 if cleaned.count("...") >= 1 or cleaned.count("…") >= 1 else 0)
            + (1 if 0 < len(tokens) <= 4 else 0)
        ),
        "sensory_awareness": hits(SENSORY_WORDS),
        "short_burst": short_sentence_count,
        "parts_language": hits(PARTS_WORDS) + _pattern_hits(INDIVIDUATION_PATTERNS, cleaned_lower),
        "self_energy": hits(SELF_ENERGY_WORDS) + _pattern_hits(CURIOSITY_PATTERNS, cleaned_lower),
        "protector_manager": hits(PROTECTOR_MANAGER_WORDS),
        "firefighter": hits(FIREFIGHTER_WORDS),
        "exile": hits(EXILE_WORDS),
        "metta": hits(METTA_WORDS) + _pattern_hits(EMPATHY_PATTERNS, cleaned_lower),
        "vipassana": hits(VIPASSANA_WORDS) + _pattern_hits(ACT_DEFUSION_PATTERNS, cleaned_lower),
        "equanimity": hits(EQUANIMITY_WORDS) + _pattern_hits(ACCEPTANCE_PATTERNS, cleaned_lower),
        "wu_wei": hits(WU_WEI_WORDS),
        "striving": hits(STRIVING_WORDS),
        "flow_state": hits(FLOW_WORDS),
        "autotelic": hits(AUTOTELIC_WORDS),
        "act_defusion": _pattern_hits(ACT_DEFUSION_PATTERNS, cleaned_lower),
        "act_values_action": _pattern_hits(ACT_VALUES_ACTION_PATTERNS, cleaned_lower),
        "avoidance_fusion": _pattern_hits(AVOIDANCE_FUSION_PATTERNS, cleaned_lower),
        "sdt_autonomy": hits(VALUES_CLUSTERS["autonomy"]) + hits(AGENCY_WORDS),
        "sdt_competence": hits(VALUES_CLUSTERS["mastery"]),
        "sdt_relatedness": hits(VALUES_CLUSTERS["connection"]) + hits(SELF_PLURAL),
        "perma_positive": hits(POSITIVE_VALENCE),
        "perma_engagement": hits(FLOW_WORDS),
        "perma_relationships": hits(VALUES_CLUSTERS["connection"]),
        "perma_meaning": hits(PURPOSE_WORDS),
        "perma_accomplishment": hits(VALUES_CLUSTERS["mastery"]) + _pattern_hits(COMMITMENT_PATTERNS, cleaned_lower),
        "dbt_assert_request": _pattern_hits(DBT_ASSERT_REQUEST_PATTERNS, cleaned_lower),
        "dbt_give": (
            _pattern_hits(EMPATHY_PATTERNS, cleaned_lower)
            + hits(GRATITUDE_WORDS)
            + _pattern_hits(HEDGING_PATTERNS, cleaned_lower)
        ),
        "dbt_fast": hits(BOUNDARY_WORDS) + _pattern_hits(BOUNDARY_PATTERNS, cleaned_lower),
        "dbt_regulation": _pattern_hits(DBT_REGULATION_PATTERNS, cleaned_lower),
        "mi_change_talk": _pattern_hits(MI_CHANGE_TALK_PATTERNS, cleaned_lower),
        "mi_sustain_talk": _pattern_hits(MI_SUSTAIN_TALK_PATTERNS, cleaned_lower),
        "nvc_observation": _pattern_hits(NVC_OBSERVATION_PATTERNS, cleaned_lower),
        "nvc_need_request": _pattern_hits(NVC_NEED_REQUEST_PATTERNS, cleaned_lower),
        "nvc_blame_eval": hits(LABELING) + _pattern_hits(DEFENSIVE_PATTERNS, cleaned_lower, ignore_negated=True),
        "growth_mindset": _pattern_hits(GROWTH_MINDSET_PATTERNS, cleaned_lower),
        "fixed_mindset": _pattern_hits(FIXED_MINDSET_PATTERNS, cleaned_lower),
        "self_compassion": _pattern_hits(SELF_COMPASSION_PATTERNS, cleaned_lower),
        "self_criticism": _pattern_hits(SELF_CRITICISM_PATTERNS, cleaned_lower),
        "emotions": emotions,
        "distinct_emotions": list(distinct_emotion_words),
    }
    score["distortions"] = (
        score["absolutist"] + score["shoulds"] + score["labeling"] + score["catastrophic"]
    )
    score["repair"] = score["repair_words"] + score["repair_phrases"]
    score["boundary"] = score["boundary_words"] + score["boundary_phrases"]
    score["acceptance"] = score["acceptance_words"] + score["acceptance_phrases"]
    score["valence_score"] = score["positive"] - score["negative"]
    score["distress_signal"] = score["negative"] + score["distress_phrases"]
    score["reflection"] = hits(REFLECTION_WORDS)

    # Value clusters
    score["values"] = {}
    for cluster_name, words in VALUES_CLUSTERS.items():
        score["values"][cluster_name] = _term_hits(cleaned_lower, tokens, words)

    # Humor
    score["humor"] = {}
    for humor_type, words in HUMOR_TYPES.items():
        score["humor"][humor_type] = _term_hits(cleaned_lower, tokens, words)

    # Shadow/projection-oriented markers
    score["shadow"] = {}
    for theme, regs in SHADOW_PATTERNS.items():
        score["shadow"][theme] = _pattern_hits(regs, cleaned_lower)

    return score


# ----------------------------- aggregation helpers ----------------------------

def _empty_agg() -> dict[str, Any]:
    agg = {
        "messages": 0,
        "words": 0,
        "redaction_tokens": 0,
        "quoted_spans_removed": 0,
        "questions": 0,
        "positive": 0,
        "negative": 0,
        "self_singular": 0,
        "self_plural": 0,
        "other_pronouns": 0,
        "absolutist": 0,
        "shoulds": 0,
        "labeling": 0,
        "catastrophic": 0,
        "distortions": 0,
        "repair": 0,
        "causal": 0,
        "profanity": 0,
        "vulnerability": 0,
        "boundary": 0,
        "gratitude": 0,
        "agency": 0,
        "acceptance": 0,
        "control_words": 0,
        "solutioning": 0,
        "defensiveness": 0,
        "commitments": 0,
        "checkins": 0,
        "permissioning": 0,
        "distress_signal": 0,
        "distress_phrases": 0,
        "reflection": 0,
        "empathy": 0,
        "hedging": 0,
        "curiosity": 0,
        "supportive_questions": 0,
        "valence_score_sum": 0,
        "emotions": Counter(),
        "distinct_emotion_words": set(),
        "values": defaultdict(int),
        "humor": defaultdict(int),
        "shadow": defaultdict(int),
        "projection_judgment": 0,
        "persona": 0,
        "authentic_self": 0,
        "individuation": 0,
        "purpose": 0,
        "pleasure": 0,
        "authentic_connection": 0,
        "victimhood": 0,
        "responsibility": 0,
        "external_control": 0,
        "internal_control": 0,
        "amor_fati": 0,
        "negative_visualization": 0,
        "aporia": 0,
        "epistemic_humility": 0,
        "certainty": 0,
    }
    for key in LOCAL_PRACTICE_METRIC_KEYS:
        agg[key] = 0
    return agg


def _merge_score(agg: dict[str, Any], s: dict[str, Any]) -> None:
    agg["messages"] += 1
    agg["words"] += s["word_count"]
    for k in (
        "redaction_tokens", "quoted_spans_removed",
        "questions", "positive", "negative", "self_singular", "self_plural",
        "other_pronouns", "absolutist", "shoulds", "labeling", "catastrophic",
        "distortions", "repair", "causal", "profanity", "empathy", "hedging",
        "curiosity", "supportive_questions", "vulnerability", "boundary", "gratitude", "agency",
        "acceptance", "control_words", "solutioning", "defensiveness",
        "commitments", "checkins", "permissioning", "distress_signal", "distress_phrases",
        "reflection", "projection_judgment", "persona", "authentic_self", "individuation",
        "purpose", "pleasure", "authentic_connection", "victimhood",
        "responsibility", "external_control", "internal_control", "amor_fati",
        "negative_visualization", "aporia", "epistemic_humility", "certainty",
        *LOCAL_PRACTICE_METRIC_KEYS,
    ):
        agg[k] += s[k]
    for k, v in s.get("values", {}).items():
        agg["values"][k] += v
    for k, v in s.get("humor", {}).items():
        agg["humor"][k] += v
    for k, v in s.get("shadow", {}).items():
        agg["shadow"][k] += v
    agg["valence_score_sum"] += s["valence_score"]
    for cat, v in s["emotions"].items():
        agg["emotions"][cat] += v
    agg["distinct_emotion_words"].update(s["distinct_emotions"])


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _safe_ts(v: Any) -> int | None:
    if not isinstance(v, (int, float)) or v <= 0 or v > 1e16:
        return None
    return int(v)


def _month_key(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m")


# ----------------------------- core analysis ----------------------------------

def _band(value: float, healthy: tuple[float, float], higher_is_better: bool = True) -> str:
    """Bucket a metric into good / amber / red.

    healthy = (amber_threshold, good_threshold). Direction depends on
    `higher_is_better`.
    """
    amber, good = healthy
    if higher_is_better:
        if value >= good:
            return "good"
        if value >= amber:
            return "amber"
        return "red"
    else:
        if value <= amber:
            return "good"
        if value <= good:
            return "amber"
        return "red"


def _confidence_label(sample_size: int, *, redaction_tokens: int = 0) -> str:
    if sample_size < 10:
        return "low"
    if sample_size < 50 or redaction_tokens > sample_size:
        return "medium"
    return "high"


def _metric_evidence(
    trigger_metric: str,
    observed: float,
    threshold: float,
    sample_size: int,
    direction: str,
    *,
    redaction_tokens: int = 0,
) -> dict[str, Any]:
    confidence = _confidence_label(sample_size, redaction_tokens=redaction_tokens)
    return {
        "trigger_metric": trigger_metric,
        "observed": round(observed, 5),
        "threshold": threshold,
        "direction": direction,
        "sample_size": sample_size,
        "confidence": confidence,
        "redaction_tokens": redaction_tokens,
    }


def _attach_recommendation_evidence(
    recs: list[dict],
    you: dict[str, Any],
    partner: dict[str, Any],
    distress_episodes: int,
    attuned_responses: int,
) -> None:
    your_messages = int(you.get("messages", 0))
    redactions = int(you.get("redaction_tokens", 0))
    evidence_by_id = {
        "empathy": _metric_evidence(
            "empathy_per_msg", you.get("empathy_per_msg", 0.0), 0.06,
            your_messages, "below", redaction_tokens=redactions,
        ),
        "attunement": _metric_evidence(
            "overall_attunement.rate", _ratio(attuned_responses, distress_episodes), 0.45,
            distress_episodes, "below",
        ),
        "distortion": _metric_evidence(
            "distortions_per_msg", you.get("distortions_per_msg", 0.0), 0.10,
            your_messages, "above", redaction_tokens=redactions,
        ),
        "self_other": _metric_evidence(
            "self_other_ratio", you.get("self_other_ratio", 0.0), 2.5,
            your_messages, "above", redaction_tokens=redactions,
        ),
        "self_other_low": _metric_evidence(
            "self_other_ratio", you.get("self_other_ratio", 0.0), 0.5,
            your_messages, "below", redaction_tokens=redactions,
        ),
        "repair": _metric_evidence(
            "repair_per_msg", you.get("repair_per_msg", 0.0), 0.02,
            your_messages, "below", redaction_tokens=redactions,
        ),
        "curiosity": _metric_evidence(
            "questions_per_msg", you.get("questions_per_msg", 0.0), 0.10,
            your_messages, "below", redaction_tokens=redactions,
        ),
        "granularity": _metric_evidence(
            "emotion_breadth", float(you.get("emotion_breadth", 0)), 12.0,
            your_messages, "below", redaction_tokens=redactions,
        ),
        "register": _metric_evidence(
            "profanity_per_msg", you.get("profanity_per_msg", 0.0), 0.08,
            your_messages, "above", redaction_tokens=redactions,
        ),
    }
    for rec in recs:
        evidence = evidence_by_id.get(rec.get("id"))
        if evidence:
            rec["evidence"] = evidence
            rec["confidence"] = evidence["confidence"]
        elif rec.get("id") == "attunement_contact":
            rec["evidence"] = {
                "trigger_metric": "contact.attunement_rate",
                "observed": None,
                "threshold": 0.25,
                "direction": "below",
                "sample_size": "per-contact distress episodes >= 5",
                "confidence": "medium",
            }
            rec["confidence"] = "medium"
        else:
            rec["confidence"] = _confidence_label(your_messages, redaction_tokens=redactions)
    if partner.get("messages", 0) < 10:
        for rec in recs:
            rec.setdefault("caveats", []).append(
                "Partner-side rates are low-confidence because the corpus has fewer than 10 incoming messages."
            )


def build_data_quality_report(
    you: dict[str, Any],
    partner: dict[str, Any],
    distress_episodes: int,
    attuned_responses: int,
) -> dict[str, Any]:
    notes: list[str] = []
    if you.get("messages", 0) < 50:
        notes.append("Your outgoing-message sample is small; per-message rates may swing sharply.")
    if partner.get("messages", 0) < 50:
        notes.append("Incoming-message sample is small; partner-side context is limited.")
    if distress_episodes < 5:
        notes.append("Attunement should be treated as low-confidence because fewer than 5 distress episodes were found.")
    if you.get("redaction_tokens", 0) > you.get("messages", 0):
        notes.append("High redaction density may suppress or distort lexical signals.")
    if you.get("quoted_spans_removed", 0) > 0 or partner.get("quoted_spans_removed", 0) > 0:
        notes.append("Attributed quotes or forwarded snippets were removed before scoring to avoid blaming quoted language on the sender.")
    return {
        "your_message_count": int(you.get("messages", 0)),
        "partner_message_count": int(partner.get("messages", 0)),
        "distress_episodes": int(distress_episodes),
        "attuned_responses": int(attuned_responses),
        "your_redaction_tokens": int(you.get("redaction_tokens", 0)),
        "partner_redaction_tokens": int(partner.get("redaction_tokens", 0)),
        "quoted_spans_removed": int(you.get("quoted_spans_removed", 0)) + int(partner.get("quoted_spans_removed", 0)),
        "confidence": _confidence_label(int(you.get("messages", 0)), redaction_tokens=int(you.get("redaction_tokens", 0))),
        "notes": notes,
    }


def strip_examples(payload: dict[str, Any]) -> dict[str, Any]:
    stripped = deepcopy(payload)

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            value.pop("examples", None)
            value.pop("examples_label", None)
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    return walk(stripped)


def _hash_contact(contact: Any) -> Any:
    if not isinstance(contact, str) or not contact:
        return contact
    if contact.startswith("[CONTACT_") and contact.endswith("]"):
        return contact
    digest = hashlib.sha256(f"{CONTACT_HASH_SALT}:{contact}".encode("utf-8")).hexdigest()[:12]
    return f"[CONTACT_{digest}]"


def hash_contact_fields(payload: dict[str, Any]) -> dict[str, Any]:
    hashed = deepcopy(payload)

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            result = {}
            for k, v in value.items():
                if k in {"contact", "worst_contact_hint"}:
                    result[k] = _hash_contact(v)
                else:
                    result[k] = walk(v)
            return result
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    return walk(hashed)


def analyze(
    convos: list[dict],
    *,
    include_examples: bool = True,
    safe_export: bool = False,
    hash_contacts: bool = False,
) -> dict[str, Any]:
    you_agg = _empty_agg()
    partner_agg = _empty_agg()

    monthly_you: dict[str, dict[str, Any]] = defaultdict(_empty_agg)
    per_contact: dict[str, dict[str, Any]] = {}

    # For attunement: group a partner's distressed turn into one episode, then
    # inspect our next outgoing message within a reasonable window. This avoids
    # over-counting bursts where a person sends several distressed messages
    # before we have had a chance to reply.
    attunement_window_ms = 4 * 3600 * 1000  # 4 hours

    examples: dict[str, list[dict]] = defaultdict(list)

    for c in convos:
        contact = c.get("contact", "[CONTACT_UNKNOWN]")
        you_ca = _empty_agg()
        partner_ca = _empty_agg()
        attuned = 0
        missed = 0
        distress_episodes = 0
        distress_turn_messages = 0
        missed_no_response = 0
        missed_unattuned_response = 0
        attunement_components: Counter[str] = Counter()
        anti_patterns = 0
        anti_attunement_components: Counter[str] = Counter()
        response_latencies_min: list[float] = []
        repair_latencies_msgs: list[int] = []

        # Sort only when every message has a valid timestamp; otherwise keep
        # source order because partial timestamp sorting can scramble context.
        msgs = _ordered_messages(c.get("messages") or [])
        scored = [(m, score_message(m.get("content") or "")) for m in msgs]

        # First pass: aggregate "you" / "partner" / per-contact / monthly.
        for m, s in scored:
            if m.get("role") == "assistant":
                _merge_score(you_agg, s)
                _merge_score(you_ca, s)
                t = _safe_ts(m.get("timestamp"))
                if t is not None:
                    _merge_score(monthly_you[_month_key(t)], s)
                # Capture salient examples for the recommendation panel.
                content = (m.get("content") or "").strip()
                if 20 <= len(content) <= 220:
                    if s["distortions"] >= 2:
                        examples["distortion"].append(
                            {"contact": contact, "content": content}
                        )
                    if s["labeling"] >= 1 or s["profanity"] >= 2:
                        examples["contempt"].append(
                            {"contact": contact, "content": content}
                        )
                    if s["empathy"] >= 1 or s["repair"] >= 1:
                        examples["empathy"].append(
                            {"contact": contact, "content": content}
                        )
            else:
                _merge_score(partner_agg, s)
                _merge_score(partner_ca, s)

        # Second pass: attunement after partner distress episodes.
        i = 0
        while i < len(scored):
            m, s = scored[i]
            if m.get("role") != "user" or not _is_distress_score(s):
                i += 1
                continue

            t_episode_start = _safe_ts(m.get("timestamp"))
            if t_episode_start is None:
                i += 1
                continue

            # Group consecutive distressed partner messages within a burst window.
            episode_end = i
            distress_turn_messages += 1
            j = i + 1
            while j < len(scored):
                m_burst, s_burst = scored[j]
                if m_burst.get("role") == "assistant":
                    break
                if m_burst.get("role") != "user" or not _is_distress_score(s_burst):
                    break
                t_burst = _safe_ts(m_burst.get("timestamp"))
                if t_burst is None or t_burst - t_episode_start > DISTRESS_BURST_MS:
                    break
                distress_turn_messages += 1
                episode_end = j
                j += 1

            distress_episodes += 1
            t_partner = _safe_ts(scored[episode_end][0].get("timestamp")) or t_episode_start

            attuned_here = False
            anti_attuned_here = False
            response_found = False
            found_repair = False
            repair_latency_msgs = 0
            for m2, s2 in scored[episode_end + 1 :]:
                if m2.get("role") != "assistant":
                    continue
                t_you = _safe_ts(m2.get("timestamp"))
                if t_you is None:
                    continue
                
                if not response_found:
                    if t_you - t_partner > attunement_window_ms:
                        break
                    response_found = True
                    response_latencies_min.append((t_you - t_partner) / 60000.0)
                    
                    if _is_attuned_response(s2):
                        attuned_here = True
                        for component, present in _attunement_components(s2).items():
                            if present:
                                attunement_components[component] += 1
                    else:
                        missed_unattuned_response += 1

                    for component, present in _anti_attunement_components(s2).items():
                        if present:
                            anti_attunement_components[component] += 1
                            anti_attuned_here = True
                    
                    if not anti_attuned_here:
                        break
                else:
                    repair_latency_msgs += 1
                    if _is_attuned_response(s2):
                        found_repair = True
                        break

            if not response_found:
                missed_no_response += 1
            if attuned_here:
                attuned += 1
            else:
                missed += 1
            if anti_attuned_here:
                anti_patterns += 1
                if found_repair:
                    repair_latencies_msgs.append(repair_latency_msgs)

            i = episode_end + 1

        per_contact[contact] = {
            "you": _finalize_agg(you_ca),
            "partner": _finalize_agg(partner_ca),
            "distress_episodes": distress_episodes,
            "distress_turn_messages": distress_turn_messages,
            "attuned_responses": attuned,
            "missed_responses": missed,
            "missed_no_response": missed_no_response,
            "missed_unattuned_response": missed_unattuned_response,
            "attunement_rate": _ratio(attuned, distress_episodes),
            "attunement_components": dict(attunement_components),
            "anti_patterns": anti_patterns,
            "anti_attunement_components": dict(anti_attunement_components),
            "median_response_latency_min": _median(response_latencies_min),
            "avg_repair_messages": sum(repair_latencies_msgs) / len(repair_latencies_msgs) if repair_latencies_msgs else 0.0,
        }

    # Trim and dedupe example sets.
    for key in examples:
        seen: set[str] = set()
        unique: list[dict] = []
        for ex in examples[key]:
            if ex["content"] in seen:
                continue
            seen.add(ex["content"])
            unique.append(ex)
            if len(unique) >= 5:
                break
        examples[key] = unique

    overall_you = _finalize_agg(you_agg)
    overall_partner = _finalize_agg(partner_agg)
    monthly_finalized = {k: _finalize_agg(v) for k, v in sorted(monthly_you.items())}

    total_distress = sum(c["distress_episodes"] for c in per_contact.values())
    total_attuned = sum(c["attuned_responses"] for c in per_contact.values())
    total_anti_patterns = sum(c.get("anti_patterns", 0) for c in per_contact.values())
    total_missed_no_response = sum(c.get("missed_no_response", 0) for c in per_contact.values())
    total_missed_unattuned = sum(c.get("missed_unattuned_response", 0) for c in per_contact.values())
    overall_attunement_components: Counter[str] = Counter()
    overall_anti_attunement_components: Counter[str] = Counter()
    for c in per_contact.values():
        overall_attunement_components.update(c.get("attunement_components", {}))
        overall_anti_attunement_components.update(c.get("anti_attunement_components", {}))
    overall_attunement = _ratio(total_attuned, total_distress)

    scorecard = build_scorecard(overall_you, overall_partner, overall_attunement)
    recommendations = build_recommendations(
        overall_you, overall_partner, overall_attunement, per_contact, examples
    )
    _attach_recommendation_evidence(
        recommendations,
        overall_you,
        overall_partner,
        total_distress,
        total_attuned,
    )
    trajectory = build_trajectory(monthly_finalized)
    formulation = build_case_formulation(
        overall_you, overall_partner, overall_attunement, per_contact
    )
    attachment = build_attachment_proxy(overall_you, overall_partner, overall_attunement)
    stoicism = build_stoicism_profile(overall_you, overall_partner, overall_attunement)
    growth_plan = build_growth_plan(
        overall_you, overall_partner, overall_attunement, recommendations
    )

    # Deep-dive add-ons for world-class reflection.
    rhythm = build_rhythm_analysis(convos)
    reflection = build_reflection_analysis(convos, overall_you)
    values = build_values_analysis(overall_you, monthly_finalized)
    humor = build_humor_analysis(overall_you, per_contact)
    actionability = build_actionability_analysis(convos)
    portfolio = build_portfolio_analysis(per_contact)
    shadow = build_shadow_analysis(overall_you)
    philosophy = build_philosophy_analysis(convos, per_contact, overall_you, overall_attunement)
    local_practice = build_local_practice_analysis(convos, overall_you, overall_partner, overall_attunement)
    prompts = build_journaling_prompts(
        overall_you,
        overall_partner,
        overall_attunement,
        recommendations,
        portfolio,
        rhythm,
    )
    third_tier = build_third_tier_analysis(convos, per_contact, overall_you, overall_attunement)

    result = {
        "metadata": {
            "metric_schema_version": METRIC_SCHEMA_VERSION,
            "lexicon_version": LEXICON_VERSION,
            "scoring_engine": "lexicon_pattern_v1",
            "privacy": {
                "raw_message_content_persisted": False,
                "examples_included": bool(include_examples and not safe_export),
                "contacts_hashed": bool(hash_contacts or safe_export),
            },
        },
        "you": overall_you,
        "partner": overall_partner,
        "overall_attunement": {
            "distress_episodes": total_distress,
            "distress_turn_messages": sum(
                c.get("distress_turn_messages", 0) for c in per_contact.values()
            ),
            "attuned_responses": total_attuned,
            "missed_responses": total_distress - total_attuned,
            "missed_no_response": total_missed_no_response,
            "missed_unattuned_response": total_missed_unattuned,
            "attunement_components": dict(overall_attunement_components),
            "anti_patterns": total_anti_patterns,
            "anti_attunement_components": dict(overall_anti_attunement_components),
            "rate": overall_attunement,
        },
        "per_contact": [
            {"contact": contact, **data} for contact, data in sorted(
                per_contact.items(),
                key=lambda kv: kv[1]["you"]["messages"],
                reverse=True,
            )
        ],
        "monthly": [
            {"month": k, **v} for k, v in monthly_finalized.items()
        ],
        "scorecard": scorecard,
        "recommendations": recommendations,
        "trajectory": trajectory,
        "formulation": formulation,
        "attachment": attachment,
        "stoicism": stoicism,
        "growth_plan": growth_plan,
        "rhythm": rhythm,
        "reflection_analysis": reflection,
        "values_analysis": values,
        "humor_analysis": humor,
        "actionability_analysis": actionability,
        "portfolio_analysis": portfolio,
        "shadow_analysis": shadow,
        "philosophy_analysis": philosophy,
        "local_practice_metrics": local_practice,
        "polyvagal_analysis": local_practice["polyvagal_analysis"],
        "ifs_analysis": local_practice["ifs_analysis"],
        "ancient_analysis": local_practice["ancient_analysis"],
        "flow_analysis": local_practice["flow_analysis"],
        "act_analysis": local_practice["act_analysis"],
        "sdt_analysis": local_practice["sdt_analysis"],
        "perma_analysis": local_practice["perma_analysis"],
        "dbt_analysis": local_practice["dbt_analysis"],
        "motivational_interviewing_analysis": local_practice["motivational_interviewing_analysis"],
        "nvc_analysis": local_practice["nvc_analysis"],
        "growth_mindset_analysis": local_practice["growth_mindset_analysis"],
        "self_compassion_analysis": local_practice["self_compassion_analysis"],
        "journaling_prompts": prompts,
        "third_tier": third_tier,
        "disclaimer": (
            "Heuristic lexicon-based analysis only. Not a clinical assessment. "
            "Numbers reflect surface patterns in language and can be wrong, "
            "especially for sarcasm, code, quoted text, and short messages."
        ),
    }
    result["data_quality"] = build_data_quality_report(
        overall_you,
        overall_partner,
        total_distress,
        total_attuned,
    )
    if safe_export or not include_examples:
        result = strip_examples(result)
    if safe_export or hash_contacts:
        result = hash_contact_fields(result)
    return result


def _finalize_agg(agg: dict[str, Any]) -> dict[str, Any]:
    msgs = agg["messages"] or 1
    def per_msg(key: str) -> float:
        return round(agg.get(key, 0) / msgs, 5)

    finalized = {
        "messages": agg["messages"],
        "words": agg["words"],
        "redaction_tokens": agg.get("redaction_tokens", 0),
        "quoted_spans_removed": agg.get("quoted_spans_removed", 0),
        "avg_words": round(agg["words"] / msgs, 2),
        "questions_per_msg": per_msg("questions"),
        "positive": agg["positive"],
        "negative": agg["negative"],
        "valence_per_msg": round(agg["valence_score_sum"] / msgs, 5),
        "self_singular": agg["self_singular"],
        "self_plural": agg["self_plural"],
        "other_pronouns": agg["other_pronouns"],
        "self_other_ratio": round(_ratio(agg["self_singular"], agg["other_pronouns"]), 3),
        "we_to_i_ratio": round(_ratio(agg["self_plural"], agg["self_singular"]), 3),
        "absolutist": agg["absolutist"],
        "shoulds": agg["shoulds"],
        "labeling": agg["labeling"],
        "catastrophic": agg["catastrophic"],
        "distortions": agg["distortions"],
        "distortions_per_msg": per_msg("distortions"),
        "repair": agg["repair"],
        "repair_per_msg": per_msg("repair"),
        "causal": agg["causal"],
        "causal_per_msg": per_msg("causal"),
        "profanity": agg["profanity"],
        "profanity_per_msg": per_msg("profanity"),
        "vulnerability": agg["vulnerability"],
        "vulnerability_per_msg": per_msg("vulnerability"),
        "boundary": agg["boundary"],
        "boundary_per_msg": per_msg("boundary"),
        "gratitude": agg["gratitude"],
        "gratitude_per_msg": per_msg("gratitude"),
        "agency": agg["agency"],
        "agency_per_msg": per_msg("agency"),
        "acceptance": agg["acceptance"],
        "acceptance_per_msg": per_msg("acceptance"),
        "control_words": agg["control_words"],
        "control_per_msg": per_msg("control_words"),
        "solutioning": agg["solutioning"],
        "solutioning_per_msg": per_msg("solutioning"),
        "defensiveness": agg["defensiveness"],
        "defensiveness_per_msg": per_msg("defensiveness"),
        "commitments": agg["commitments"],
        "commitments_per_msg": per_msg("commitments"),
        "checkins": agg["checkins"],
        "checkins_per_msg": per_msg("checkins"),
        "permissioning": agg["permissioning"],
        "permissioning_per_msg": per_msg("permissioning"),
        "distress_signal": agg.get("distress_signal", 0),
        "distress_signal_per_msg": per_msg("distress_signal"),
        "distress_phrases": agg.get("distress_phrases", 0),
        "distress_phrases_per_msg": per_msg("distress_phrases"),
        "empathy": agg["empathy"],
        "empathy_per_msg": per_msg("empathy"),
        "hedging": agg["hedging"],
        "hedging_per_msg": per_msg("hedging"),
        "curiosity": agg["curiosity"],
        "curiosity_per_msg": per_msg("curiosity"),
        "supportive_questions": agg.get("supportive_questions", 0),
        "supportive_questions_per_msg": per_msg("supportive_questions"),
        "reflection": agg["reflection"],
        "reflection_per_msg": per_msg("reflection"),
        "projection_judgment": agg.get("projection_judgment", 0),
        "projection_judgment_per_msg": per_msg("projection_judgment"),
        "persona": agg.get("persona", 0),
        "persona_per_msg": per_msg("persona"),
        "authentic_self": agg.get("authentic_self", 0),
        "authentic_self_per_msg": per_msg("authentic_self"),
        "individuation": agg.get("individuation", 0),
        "individuation_per_msg": per_msg("individuation"),
        "purpose": agg.get("purpose", 0),
        "purpose_per_msg": per_msg("purpose"),
        "pleasure": agg.get("pleasure", 0),
        "pleasure_per_msg": per_msg("pleasure"),
        "authentic_connection": agg.get("authentic_connection", 0),
        "authentic_connection_per_msg": per_msg("authentic_connection"),
        "victimhood": agg.get("victimhood", 0),
        "victimhood_per_msg": per_msg("victimhood"),
        "responsibility": agg.get("responsibility", 0),
        "responsibility_per_msg": per_msg("responsibility"),
        "external_control": agg.get("external_control", 0),
        "external_control_per_msg": per_msg("external_control"),
        "internal_control": agg.get("internal_control", 0),
        "internal_control_per_msg": per_msg("internal_control"),
        "amor_fati": agg.get("amor_fati", 0),
        "amor_fati_per_msg": per_msg("amor_fati"),
        "negative_visualization": agg.get("negative_visualization", 0),
        "negative_visualization_per_msg": per_msg("negative_visualization"),
        "aporia": agg.get("aporia", 0),
        "aporia_per_msg": per_msg("aporia"),
        "epistemic_humility": agg.get("epistemic_humility", 0),
        "epistemic_humility_per_msg": per_msg("epistemic_humility"),
        "certainty": agg.get("certainty", 0),
        "certainty_per_msg": per_msg("certainty"),
        "values": dict(agg.get("values", {})),
        "humor": dict(agg.get("humor", {})),
        "shadow": dict(agg.get("shadow", {})),
        "emotions": dict(agg["emotions"]),
        "distinct_emotion_words": sorted(agg["distinct_emotion_words"]),
        "emotion_breadth": len(agg["distinct_emotion_words"]),
    }
    for key in LOCAL_PRACTICE_METRIC_KEYS:
        finalized[key] = agg.get(key, 0)
        finalized[f"{key}_per_msg"] = per_msg(key)
    return finalized


# ----------------------------- scorecard / recs -------------------------------

def build_scorecard(you: dict, partner: dict, attunement: float) -> list[dict]:
    """Translate raw rates into bands + short labels for the UI."""
    cards: list[dict] = []

    def card(key, label, value, value_text, band, healthy_text, why):
        cards.append({
            "key": key, "label": label, "value": value, "display": value_text,
            "band": band, "healthy_text": healthy_text, "why": why,
        })

    card(
        "empathy",
        "Empathy markers per message",
        you["empathy_per_msg"],
        f"{you['empathy_per_msg']:.3f}",
        _band(you["empathy_per_msg"], (0.03, 0.06), higher_is_better=True),
        "Healthy ≥ 0.06 · Watch < 0.03",
        "Phrases that explicitly validate the other person — 'that makes sense', 'that sounds hard', 'I hear you'.",
    )
    card(
        "attunement",
        "Attunement after partner distress",
        attunement,
        f"{attunement * 100:.0f}%",
        _band(attunement, (0.25, 0.45), higher_is_better=True),
        "Healthy ≥ 45% · Watch < 25%",
        "Of partner distress episodes (bursts within 30 min count once), the share where your next reply within 4h carried empathy, repair, curiosity, permission, or gratitude.",
    )
    card(
        "curiosity",
        "Questions per message",
        you["questions_per_msg"],
        f"{you['questions_per_msg']:.3f}",
        _band(you["questions_per_msg"], (0.10, 0.18), higher_is_better=True),
        "Healthy ≥ 0.18 · Watch < 0.10",
        "How often you ask questions. Curiosity is the simplest empathic move and a strong predictor of relationship satisfaction.",
    )
    card(
        "distortion",
        "Cognitive-distortion words per message",
        you["distortions_per_msg"],
        f"{you['distortions_per_msg']:.3f}",
        _band(you["distortions_per_msg"], (0.10, 0.18), higher_is_better=False),
        "Healthy ≤ 0.10 · Watch > 0.18",
        "Absolutist (always/never/everyone), shoulds (must/should), labeling (idiot/loser), catastrophizing (disaster/ruined). High rates predict rumination and relational tension.",
    )
    card(
        "self_other",
        "Self/Other pronoun ratio (I·me·my : you·your)",
        you["self_other_ratio"],
        f"{you['self_other_ratio']:.2f}",
        _band(you["self_other_ratio"], (1.5, 2.5), higher_is_better=False),
        "Healthy ≤ 1.5 · Watch > 2.5",
        "Persistently self-referential language correlates with depressive rumination and reduced perspective-taking. Very low (≪ 0.5) can also indicate over-accommodating.",
    )
    card(
        "repair",
        "Repair markers per message",
        you["repair_per_msg"],
        f"{you['repair_per_msg']:.3f}",
        _band(you["repair_per_msg"], (0.02, 0.05), higher_is_better=True),
        "Healthy ≥ 0.05 · Watch < 0.02",
        "Explicit repair language ('sorry', 'my bad', 'I shouldn't have'). Gottman's research treats repair attempts as the single strongest predictor of relationship durability.",
    )
    card(
        "valence",
        "Average valence per message",
        you["valence_per_msg"],
        f"{you['valence_per_msg']:+.3f}",
        _band(you["valence_per_msg"], (-0.05, 0.10), higher_is_better=True),
        "Healthy ≥ +0.10 · Watch < −0.05",
        "Positive minus negative emotion words. Strongly negative averages can indicate venting outpacing repair.",
    )
    card(
        "granularity",
        "Emotion vocabulary breadth",
        you["emotion_breadth"],
        str(you["emotion_breadth"]),
        _band(you["emotion_breadth"], (12, 20), higher_is_better=True),
        "Healthy ≥ 20 distinct · Watch < 12",
        "Number of distinct emotion words used. Higher emotional granularity is linked to better regulation and lower clinical risk (Barrett et al.).",
    )
    card(
        "insight",
        "Causal / insight words per message",
        you["causal_per_msg"],
        f"{you['causal_per_msg']:.3f}",
        _band(you["causal_per_msg"], (0.05, 0.10), higher_is_better=True),
        "Healthy ≥ 0.10 · Watch < 0.05",
        "'Because', 'realize', 'understand', 'reason', 'why' — Pennebaker-style markers of meaning-making, which predict resilience after stress.",
    )
    return cards


def build_recommendations(
    you: dict,
    partner: dict,
    attunement: float,
    per_contact: dict,
    examples: dict[str, list[dict]],
) -> list[dict]:
    recs: list[dict] = []

    if you["empathy_per_msg"] < 0.06:
        sev = "red" if you["empathy_per_msg"] < 0.03 else "amber"
        recs.append({
            "id": "empathy",
            "severity": sev,
            "title": "Surface explicit validation more often",
            "metric": (
                f"{you['empathy_per_msg']:.3f} explicit empathy markers per message "
                f"({you['empathy']} across {you['messages']} of your messages)."
            ),
            "guidance": (
                "Validation is brief and cheap, but rare in your corpus. Before "
                "advice or analysis, try a one-line acknowledgment: 'that sounds "
                "exhausting', 'that makes sense', 'I hear you'. Validation does "
                "not mean agreement — it means the other person feels seen, "
                "which is what unlocks the rest of the conversation."
            ),
            "examples_label": "What it looks like when you do it well",
            "examples": examples.get("empathy", [])[:3],
        })

    if attunement < 0.45:
        sev = "red" if attunement < 0.25 else "amber"
        recs.append({
            "id": "attunement",
            "severity": sev,
            "title": "Close the attunement gap after partner distress",
            "metric": (
                f"{attunement * 100:.0f}% of moments when a contact sounded "
                f"distressed got an empathic / curious reply from you within "
                f"4 hours."
            ),
            "guidance": (
                "When a partner uses high-negative-valence language, the "
                "developmental task is co-regulation, not problem-solving. The "
                "first turn after their distress is the most diagnostic moment "
                "in the whole exchange. A simple template: name the feeling "
                "you heard, validate it, then ask one open question. Save "
                "advice for after they confirm you understood."
            ),
        })

    if you["distortions_per_msg"] > 0.10:
        sev = "red" if you["distortions_per_msg"] > 0.18 else "amber"
        biggest = max(
            (("absolutist", you["absolutist"]),
             ("shoulds", you["shoulds"]),
             ("labeling", you["labeling"]),
             ("catastrophic", you["catastrophic"])),
            key=lambda kv: kv[1],
        )
        recs.append({
            "id": "distortion",
            "severity": sev,
            "title": "Watch for cognitive distortions in your own messages",
            "metric": (
                f"{you['distortions_per_msg']:.3f} distortion-flag words per "
                f"message. Top category: '{biggest[0]}' ({biggest[1]} hits)."
            ),
            "guidance": (
                "Absolutist words ('always/never'), shoulds, labeling, and "
                "catastrophizing are the four classic Beck/Burns distortions. "
                "They are a private language pattern that leaks outward in "
                "tense exchanges. A useful rewrite is: replace 'always/never' "
                "with 'often/rarely', replace 'should' with 'I'd like' or 'I "
                "wish', and notice when 'disaster' really means 'inconvenient'."
            ),
            "examples_label": "Recent messages flagged with multiple distortion markers",
            "examples": examples.get("distortion", [])[:3],
        })

    if you["self_other_ratio"] > 2.5:
        recs.append({
            "id": "self_other",
            "severity": "amber",
            "title": "Balance self-reference with other-reference",
            "metric": (
                f"Your I:you ratio is {you['self_other_ratio']:.2f} — high "
                f"self-reference can indicate rumination or reduced perspective-"
                f"taking."
            ),
            "guidance": (
                "Try one of these in your next reply: ask a question about "
                "their experience, name something specific they said, or "
                "switch the frame from 'I think X' to 'what's that like for "
                "you?' Pennebaker's work shows that flexible movement between "
                "I and you is a marker of healthy regulation."
            ),
        })
    elif you["self_other_ratio"] < 0.5:
        recs.append({
            "id": "self_other_low",
            "severity": "amber",
            "title": "Bring more of yourself into the conversation",
            "metric": (
                f"Your I:you ratio is {you['self_other_ratio']:.2f} — very low "
                f"self-reference can indicate over-accommodating or avoidance "
                f"of vulnerability."
            ),
            "guidance": (
                "If you tend to ask without sharing, the relationship can "
                "skew into a counselor/client dynamic. Practice 1:1 turns: "
                "for every question you ask, share a corresponding piece of "
                "your own experience using an 'I feel … because …' frame."
            ),
        })

    if you["repair_per_msg"] < 0.02 and you["negative"] >= 50:
        recs.append({
            "id": "repair",
            "severity": "amber",
            "title": "Build the repair muscle",
            "metric": (
                f"{you['repair_per_msg']:.3f} explicit repair markers per "
                f"message, against {you['negative']} negative-valence hits in "
                f"your own messages."
            ),
            "guidance": (
                "Gottman's research treats repair attempts as the single "
                "strongest predictor of relationship durability. After a tense "
                "exchange, even a small explicit repair — 'sorry, that came "
                "out sharper than I meant', 'my bad on the tone earlier' — "
                "tends to disproportionately reset the dynamic."
            ),
        })

    if you["questions_per_msg"] < 0.10:
        recs.append({
            "id": "curiosity",
            "severity": "amber",
            "title": "Ask more questions",
            "metric": (
                f"{you['questions_per_msg']:.3f} questions per message. "
                f"Curiosity is the cheapest empathic move available."
            ),
            "guidance": (
                "A useful pattern: for every two declarative messages you "
                "send, send one open-ended question. Open questions invite "
                "self-disclosure, which is what gives a relationship room to "
                "develop over time."
            ),
        })

    if you["emotion_breadth"] < 12:
        recs.append({
            "id": "granularity",
            "severity": "amber",
            "title": "Expand emotional vocabulary",
            "metric": (
                f"Only {you['emotion_breadth']} distinct emotion words across "
                f"{you['messages']} of your messages."
            ),
            "guidance": (
                "Higher emotional granularity (more precise emotion words) is "
                "linked in Lisa Feldman Barrett's work to better regulation "
                "and lower psychopathology risk. Replace generic 'good/bad' "
                "with more precise candidates: relieved, content, restless, "
                "uneasy, grateful, drained, hopeful, embarrassed, indignant. "
                "The vocabulary itself becomes a regulation tool."
            ),
        })

    if you["profanity_per_msg"] > 0.08 or examples.get("contempt"):
        sev = "red" if you["profanity_per_msg"] > 0.15 else "amber"
        recs.append({
            "id": "register",
            "severity": sev,
            "title": "Audit register in tense exchanges",
            "metric": (
                f"{you['profanity_per_msg']:.3f} profanity hits per message. "
                f"Profanity often functions as expressive punctuation — the "
                f"question is whether it ever combines with labeling."
            ),
            "guidance": (
                "Gottman flags contempt (labeling + sarcasm) as the single "
                "strongest predictor of relationship dissolution. Profanity "
                "itself is fine; profanity directed at the other person "
                "('idiot', 'pathetic', etc.) is the line worth watching."
            ),
            "examples_label": "Messages where labeling or heavy profanity co-occur",
            "examples": examples.get("contempt", [])[:3],
        })

    contacts_sorted = sorted(
        [c for c in per_contact.values() if c["distress_episodes"] >= 5],
        key=lambda c: c["attunement_rate"],
    )
    if contacts_sorted:
        worst = contacts_sorted[0]
        if worst["attunement_rate"] < 0.25:
            recs.append({
                "id": "attunement_contact",
                "severity": "amber",
                "title": "One specific relationship to attend to",
                "metric": (
                    f"With this contact you replied empathically to "
                    f"{worst['attuned_responses']} of {worst['distress_episodes']} "
                    f"distress moments — the lowest attunement rate among "
                    f"contacts with at least 5 such moments."
                ),
                "guidance": (
                    "When attunement is consistently low with one specific "
                    "person, the developmental question is usually about "
                    "that relationship's role for you — not about empathy in "
                    "general. Patterns to look for: are you over-fixing, "
                    "over-explaining, or going silent when they're upset? "
                    "Each pattern has a different repair."
                ),
                "contact": worst.get("contact"),
            })

    return recs


def build_trajectory(monthly: dict[str, dict]) -> dict[str, Any]:
    """Compare the first half of months to the second half for a trend signal."""
    months = list(monthly.values())
    if len(months) < 2:
        return {"available": False}
    half = max(1, len(months) // 2)
    early = months[:half]
    late = months[half:]

    def avg(vs):
        return sum(vs) / len(vs) if vs else 0.0

    keys = [
        ("empathy_per_msg", True),
        ("questions_per_msg", True),
        ("distortions_per_msg", False),
        ("repair_per_msg", True),
        ("self_other_ratio", False),
        ("valence_per_msg", True),
        ("causal_per_msg", True),
    ]
    rows: list[dict] = []
    for key, higher_is_better in keys:
        early_v = avg([m[key] for m in early])
        late_v = avg([m[key] for m in late])
        delta = late_v - early_v
        improving = (delta > 0) if higher_is_better else (delta < 0)
        if abs(delta) < 1e-4:
            direction = "flat"
        else:
            direction = "improving" if improving else "regressing"
        rows.append({
            "key": key,
            "early": round(early_v, 4),
            "late": round(late_v, 4),
            "delta": round(delta, 4),
            "direction": direction,
        })
    return {"available": True, "rows": rows}


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _score_100(v: float) -> int:
    return int(round(_clamp01(v) * 100))


def build_case_formulation(
    you: dict,
    partner: dict,
    attunement: float,
    per_contact: dict,
) -> dict[str, Any]:
    """A compact clinical-style formulation without making clinical claims."""
    partner_vulnerability = partner["vulnerability_per_msg"]
    your_vulnerability = you["vulnerability_per_msg"]
    vulnerability_match = _ratio(your_vulnerability, partner_vulnerability)
    distress_contacts = [
        c for c in per_contact.values() if c["distress_episodes"] >= 3
    ]
    uneven_attunement = (
        max((c["attunement_rate"] for c in distress_contacts), default=0.0)
        - min((c["attunement_rate"] for c in distress_contacts), default=0.0)
        if len(distress_contacts) >= 2
        else 0.0
    )

    hypotheses: list[dict[str, str]] = []
    if attunement < 0.25:
        hypotheses.append({
            "label": "Co-regulation may be under-used",
            "evidence": (
                f"Attuned replies after partner distress: {attunement * 100:.0f}%."
            ),
            "meaning": (
                "In developmental terms, the first reply after distress is a "
                "bid for co-regulation. Low attunement usually means the reply "
                "moves to facts, solutions, humor, silence, or self-reference "
                "before the other person feels emotionally met."
            ),
        })
    if you["repair_per_msg"] < 0.02:
        hypotheses.append({
            "label": "Repair appears sparse relative to emotional intensity",
            "evidence": (
                f"Repair markers: {you['repair_per_msg']:.3f}/message; "
                f"negative-valence hits in your messages: {you['negative']}."
            ),
            "meaning": (
                "The corpus shows emotional range, but fewer explicit rupture-"
                "repair moves. That can make conversations depend on time "
                "passing instead of active repair."
            ),
        })
    if vulnerability_match < 0.70 and partner_vulnerability > 0:
        hypotheses.append({
            "label": "Contacts may show more vulnerability than you mirror",
            "evidence": (
                f"Your vulnerability markers: {your_vulnerability:.3f}/msg; "
                f"contacts: {partner_vulnerability:.3f}/msg."
            ),
            "meaning": (
                "When the other side discloses more fear/sadness/need than you "
                "do, relationships can drift into advisor/listener dynamics. "
                "Mirroring one precise feeling can rebalance the exchange."
            ),
        })
    if you["distortions_per_msg"] > 0.10:
        hypotheses.append({
            "label": "Stress language has a cognitive-distortion signature",
            "evidence": (
                f"Distortion-flag words: {you['distortions_per_msg']:.3f}/msg "
                f"({you['absolutist']} absolutist, {you['shoulds']} shoulds)."
            ),
            "meaning": (
                "Always/never/should language is not a character flaw. It is "
                "often the nervous system trying to create certainty under "
                "stress. The growth move is precision, not self-criticism."
            ),
        })
    if you["boundary_per_msg"] < 0.015 and you["self_other_ratio"] < 0.75:
        hypotheses.append({
            "label": "Boundaries may be implicit rather than named",
            "evidence": (
                f"Boundary markers: {you['boundary_per_msg']:.3f}/msg; "
                f"I:you ratio: {you['self_other_ratio']:.2f}."
            ),
            "meaning": (
                "Low boundary language combined with other-focused language can "
                "mean you stay accommodating until tension has already built."
            ),
        })
    if uneven_attunement > 0.35:
        hypotheses.append({
            "label": "Attunement may be relationship-specific",
            "evidence": f"Spread between best and worst distress attunement: {uneven_attunement * 100:.0f} points.",
            "meaning": (
                "The issue may not be a global empathy skill. Different people "
                "may pull different roles from you: fixer, analyst, avoider, "
                "performer, or secure base."
            ),
        })

    if not hypotheses:
        hypotheses.append({
            "label": "No single dominant risk pattern",
            "evidence": "Most high-level indicators are in or near their healthy bands.",
            "meaning": (
                "Use the lower-level tables to tune specific relationships "
                "rather than assuming one global communication problem."
            ),
        })

    strengths = [
        {
            "label": "Curiosity capacity",
            "evidence": f"{you['questions_per_msg']:.3f} questions per outgoing message.",
            "meaning": "You already ask enough questions for curiosity to become the bridge into deeper validation.",
        },
        {
            "label": "Positive emotional tone",
            "evidence": f"Average valence: {you['valence_per_msg']:+.3f}/message.",
            "meaning": "The overall emotional register is not cynical or chronically negative.",
        },
        {
            "label": "Emotion vocabulary",
            "evidence": f"{you['emotion_breadth']} distinct emotion words.",
            "meaning": "There is enough emotional vocabulary to support more precise reflection and self-regulation.",
        },
    ]

    return {
        "summary": (
            "The highest-leverage growth edge is not becoming more emotional; "
            "it is sequencing. Your data suggests you often have curiosity and "
            "positive intent available, but the first reply after distress does "
            "not consistently lead with co-regulation."
        ),
        "hypotheses": hypotheses[:5],
        "strengths": strengths,
        "vulnerability_match": round(vulnerability_match, 3),
        "uneven_attunement": round(uneven_attunement, 3),
    }


def build_attachment_proxy(you: dict, partner: dict, attunement: float) -> dict[str, Any]:
    """Very rough relational stance proxy from text behavior."""
    secure = (
        0.35 * _clamp01(attunement / 0.45)
        + 0.20 * _clamp01(you["empathy_per_msg"] / 0.06)
        + 0.15 * _clamp01(you["repair_per_msg"] / 0.05)
        + 0.15 * _clamp01(you["questions_per_msg"] / 0.18)
        + 0.15 * (1.0 - _clamp01(you["distortions_per_msg"] / 0.18))
    )
    anxious = (
        0.30 * _clamp01(you["distortions_per_msg"] / 0.18)
        + 0.25 * _clamp01(you["negative"] / max(1, you["positive"] + you["negative"]))
        + 0.20 * _clamp01(you["self_other_ratio"] / 2.5)
        + 0.15 * _clamp01(you["questions_per_msg"] / 0.35)
        + 0.10 * (1.0 - _clamp01(you["repair_per_msg"] / 0.05))
    )
    avoidant = (
        0.30 * (1.0 - _clamp01(you["empathy_per_msg"] / 0.06))
        + 0.25 * (1.0 - _clamp01(you["vulnerability_per_msg"] / max(0.001, partner["vulnerability_per_msg"])))
        + 0.20 * _clamp01(you["solutioning_per_msg"] / 0.05)
        + 0.15 * (1.0 - _clamp01(you["repair_per_msg"] / 0.05))
        + 0.10 * _clamp01(you["defensiveness_per_msg"] / 0.03)
    )

    styles = [
        {"key": "secure", "label": "Secure-base behavior", "score": _score_100(secure)},
        {"key": "anxious", "label": "Anxious activation", "score": _score_100(anxious)},
        {"key": "avoidant", "label": "Avoidant deactivation", "score": _score_100(avoidant)},
    ]
    primary = max(styles, key=lambda s: s["score"])

    return {
        "primary": primary,
        "styles": styles,
        "interpretation": (
            "This is not an attachment diagnosis. It is a text-behavior proxy: "
            "secure-base behavior means validation + repair + curiosity under "
            "stress; anxious activation means threat-amplifying language; "
            "avoidant deactivation means low vulnerability/validation or early "
            "solutioning before emotional contact."
        ),
        "moves": [
            "Secure move: validate first, ask one open question, then offer help.",
            "Anxious move: slow certainty language; replace always/never with often/rarely.",
            "Avoidant move: add one feeling word before facts, humor, or solutions.",
        ],
    }


def build_stoicism_profile(you: dict, partner: dict, attunement: float) -> dict[str, Any]:
    """Translate communication metrics into Stoic virtue/practice framing."""
    wisdom = (
        0.45 * _clamp01(you["causal_per_msg"] / 0.10)
        + 0.35 * _clamp01(you["questions_per_msg"] / 0.18)
        + 0.20 * _clamp01(you["emotion_breadth"] / 20.0)
    )
    courage = (
        0.45 * _clamp01(you["vulnerability_per_msg"] / 0.16)
        + 0.25 * _clamp01(you["boundary_per_msg"] / 0.03)
        + 0.30 * _clamp01(you["repair_per_msg"] / 0.05)
    )
    justice = (
        0.45 * _clamp01(you["empathy_per_msg"] / 0.06)
        + 0.35 * _clamp01(attunement / 0.45)
        + 0.20 * _clamp01(you["gratitude_per_msg"] / 0.03)
    )
    temperance = (
        0.45 * (1.0 - _clamp01(you["distortions_per_msg"] / 0.18))
        + 0.25 * (1.0 - _clamp01(you["profanity_per_msg"] / 0.15))
        + 0.20 * _clamp01(you["hedging_per_msg"] / 0.12)
        + 0.10 * _clamp01(you["acceptance_per_msg"] / 0.04)
    )

    control_ratio = _ratio(you["agency"] + you["acceptance"], you["control_words"] + 1)
    impressions_heat = you["distortions_per_msg"] + you["catastrophic"] / max(1, you["messages"])

    virtues = [
        {
            "key": "wisdom",
            "label": "Wisdom",
            "score": _score_100(wisdom),
            "meaning": "Curiosity, causal insight, and precision about feelings.",
        },
        {
            "key": "courage",
            "label": "Courage",
            "score": _score_100(courage),
            "meaning": "Naming needs, boundaries, vulnerability, and repairs directly.",
        },
        {
            "key": "justice",
            "label": "Justice",
            "score": _score_100(justice),
            "meaning": "Relational fairness: validation, gratitude, and attunement to another person's distress.",
        },
        {
            "key": "temperance",
            "label": "Temperance",
            "score": _score_100(temperance),
            "meaning": "Restraint under stress: fewer distortions, less contempt, more humility.",
        },
    ]

    practices = [
        {
            "title": "Dichotomy of control rewrite",
            "when": "Use when you notice should/always/never/control language.",
            "script": (
                "Write two columns: 'Not mine' (their reaction, timing, mood) "
                "and 'Mine' (tone, honesty, repair, next action). Reply only "
                "from the 'Mine' column."
            ),
            "metric": f"Control/agency ratio: {control_ratio:.2f}",
        },
        {
            "title": "Pause before impressions",
            "when": "Use when a message feels unfair or triggering.",
            "script": (
                "Before replying: 'This is my impression, not the fact.' Then "
                "rewrite one absolutist or catastrophic word into a precise one."
            ),
            "metric": f"Impression heat: {impressions_heat:.3f}/msg",
        },
        {
            "title": "Justice before advice",
            "when": "Use after partner distress.",
            "script": (
                "First sentence: validate. Second sentence: ask. Third sentence "
                "only if invited: offer help. This operationalizes Stoic justice "
                "as treating the other person's inner life as real."
            ),
            "metric": f"Distress attunement: {attunement * 100:.0f}%",
        },
        {
            "title": "Evening review",
            "when": "Use daily for 3 minutes.",
            "script": (
                "Ask: Where did I act with wisdom, courage, justice, temperance? "
                "Where did impulse answer before character? What one repair is "
                "available tomorrow?"
            ),
            "metric": f"Repair markers: {you['repair_per_msg']:.3f}/msg",
        },
    ]

    return {
        "virtues": virtues,
        "control_ratio": round(control_ratio, 3),
        "impressions_heat": round(impressions_heat, 3),
        "practices": practices,
        "summary": (
            "Stoicism here is not emotional suppression. The data-driven Stoic "
            "goal is to separate first impressions from chosen response: validate "
            "what is real for the other person, act only where you have agency, "
            "and repair quickly when impulse outruns virtue."
        ),
    }


def build_growth_plan(
    you: dict,
    partner: dict,
    attunement: float,
    recommendations: list[dict],
) -> dict[str, Any]:
    focus = "attunement"
    if you["distortions_per_msg"] > 0.18:
        focus = "cognitive precision"
    elif you["repair_per_msg"] < 0.02:
        focus = "repair"
    elif you["vulnerability_per_msg"] < partner["vulnerability_per_msg"] * 0.7:
        focus = "reciprocal vulnerability"

    exercises = [
        {
            "name": "The 3-line attuned reply",
            "cadence": "Use in the next 10 emotionally loaded replies.",
            "steps": [
                "Name the feeling: 'That sounds frustrating / scary / lonely.'",
                "Validate: 'It makes sense you would feel that way.'",
                "Ask: 'Do you want comfort, a thought partner, or help solving it?'",
            ],
            "success_metric": "Raise distress attunement toward 25% first, then 45%.",
        },
        {
            "name": "Precision swap",
            "cadence": "Use whenever you write always, never, should, must, or disaster.",
            "steps": [
                "Circle the absolute word.",
                "Replace it with a frequency or preference: often, rarely, I wish, I prefer.",
                "Add one concrete observation instead of a global conclusion.",
            ],
            "success_metric": "Lower distortion words/message below 0.10.",
        },
        {
            "name": "Repair within 24 hours",
            "cadence": "Use after any tense exchange.",
            "steps": [
                "Name your part without over-explaining.",
                "Say what you intended and what impact you see.",
                "Make one small next-time commitment.",
            ],
            "success_metric": "Raise repair markers/message above 0.02, then 0.05.",
        },
        {
            "name": "One feeling before one fact",
            "cadence": "Use when you want to analyze, advise, or joke after someone discloses.",
            "steps": [
                "Write the factual reply you want to send.",
                "Prepend one honest feeling or reflection.",
                "Only then send the analysis/advice if it still fits.",
            ],
            "success_metric": "Increase vulnerability mirroring without lowering curiosity.",
        },
    ]

    weekly_review = [
        "Which contact had the lowest attunement this week?",
        "Where did I answer distress with facts before validation?",
        "What repair did I avoid because it felt awkward?",
        "Which repeated word (always, never, should, must) showed up under stress?",
        "What is one boundary I can name earlier next time?",
    ]

    return {
        "primary_focus": focus,
        "why": (
            "This focus is selected from the largest red/amber gaps in the "
            "current corpus, not from a personality label."
        ),
        "exercises": exercises,
        "weekly_review": weekly_review,
        "next_30_days": [
            "Week 1: only practice the 3-line attuned reply; do not optimize everything.",
            "Week 2: add precision swaps for should/always/never language.",
            "Week 3: add repair within 24 hours after friction.",
            "Week 4: review the report again and compare attunement, repair, and distortion rates.",
        ],
        "top_recommendation_ids": [r["id"] for r in recommendations[:3]],
    }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int(round((len(s) - 1) * q))))
    return s[idx]


def build_rhythm_analysis(convos: list[dict]) -> dict[str, Any]:
    """Rhythm & relational investment diagnostics."""
    rhythm = {
        "available": True,
        "summary": "Response timing and initiation patterns reveal relational investment and regulation habits.",
        "per_contact": [],
        "latency_hist_you_min": [],
        "latency_hist_partner_min": [],
        "global_initiation_balance": 0.0,
        "high_burst_contacts": 0,
        "slow_reply_contacts": 0,
    }

    total_initiated_by_you = 0
    total_conversations = 0
    all_you_lat_min: list[float] = []
    all_partner_lat_min: list[float] = []

    bins = [(0, 5), (5, 30), (30, 120), (120, 360), (360, 1440), (1440, 10_000_000)]
    bin_labels = ["0-5m", "5-30m", "30m-2h", "2-6h", "6-24h", "24h+"]
    hist_you = {label: 0 for label in bin_labels}
    hist_partner = {label: 0 for label in bin_labels}

    for c in convos:
        contact = c.get("contact", "[CONTACT_UNKNOWN]")
        messages = c.get("messages", [])
        if not messages:
            continue
        sorted_msgs = sorted(messages, key=lambda m: _safe_ts(m.get("timestamp")) or 0)
        you_msgs = [m for m in sorted_msgs if m.get("role") == "assistant"]
        partner_msgs = [m for m in sorted_msgs if m.get("role") == "user"]
        if not you_msgs and not partner_msgs:
            continue

        total_conversations += 1
        first_you = _safe_ts(you_msgs[0].get("timestamp")) if you_msgs else None
        first_partner = _safe_ts(partner_msgs[0].get("timestamp")) if partner_msgs else None
        initiated_by_you = bool(first_you and (not first_partner or first_you < first_partner))
        if initiated_by_you:
            total_initiated_by_you += 1

        lat_you_s: list[float] = []
        lat_partner_s: list[float] = []
        prev_role = None
        prev_ts = None
        for m in sorted_msgs:
            role = m.get("role")
            ts = _safe_ts(m.get("timestamp"))
            if not ts:
                continue
            if prev_role and prev_ts and role != prev_role:
                d_s = (ts - prev_ts) / 1000.0
                if 0 < d_s < 3 * 24 * 3600:
                    if role == "assistant":
                        lat_you_s.append(d_s)
                    else:
                        lat_partner_s.append(d_s)
            prev_role, prev_ts = role, ts

        lat_you_min = [x / 60.0 for x in lat_you_s]
        lat_partner_min = [x / 60.0 for x in lat_partner_s]
        all_you_lat_min.extend(lat_you_min)
        all_partner_lat_min.extend(lat_partner_min)

        for v in lat_you_min:
            for (lo, hi), label in zip(bins, bin_labels):
                if lo <= v < hi:
                    hist_you[label] += 1
                    break
        for v in lat_partner_min:
            for (lo, hi), label in zip(bins, bin_labels):
                if lo <= v < hi:
                    hist_partner[label] += 1
                    break

        your_count = len(you_msgs)
        partner_count = len(partner_msgs)
        total = max(1, your_count + partner_count)
        burst_score = your_count / total
        reciprocity = min(your_count, partner_count) / max(1, max(your_count, partner_count))
        rhythm["per_contact"].append({
            "contact": contact,
            "your_messages": your_count,
            "partner_messages": partner_count,
            "initiated_by_you": initiated_by_you,
            "avg_response_latency_you_min": round(sum(lat_you_min) / len(lat_you_min), 2) if lat_you_min else None,
            "avg_response_latency_partner_min": round(sum(lat_partner_min) / len(lat_partner_min), 2) if lat_partner_min else None,
            "p90_latency_you_min": round(_percentile(lat_you_min, 0.9), 2) if lat_you_min else None,
            "p90_latency_partner_min": round(_percentile(lat_partner_min, 0.9), 2) if lat_partner_min else None,
            "burst_score": round(burst_score, 3),
            "reciprocity": round(reciprocity, 3),
            "energy_balance": round((your_count - partner_count) / total, 3),
        })
        if burst_score > 0.62:
            rhythm["high_burst_contacts"] += 1
        if lat_you_min and (sum(lat_you_min) / len(lat_you_min)) > 360:
            rhythm["slow_reply_contacts"] += 1

    rhythm["global_initiation_balance"] = round(total_initiated_by_you / max(1, total_conversations), 3)
    rhythm["latency_hist_you_min"] = [{"label": k, "value": v} for k, v in hist_you.items()]
    rhythm["latency_hist_partner_min"] = [{"label": k, "value": v} for k, v in hist_partner.items()]
    rhythm["global_you_latency"] = {
        "median_min": round(_percentile(all_you_lat_min, 0.5), 2) if all_you_lat_min else None,
        "p90_min": round(_percentile(all_you_lat_min, 0.9), 2) if all_you_lat_min else None,
    }
    rhythm["global_partner_latency"] = {
        "median_min": round(_percentile(all_partner_lat_min, 0.5), 2) if all_partner_lat_min else None,
        "p90_min": round(_percentile(all_partner_lat_min, 0.9), 2) if all_partner_lat_min else None,
    }
    rhythm["per_contact"].sort(key=lambda r: r["your_messages"], reverse=True)
    return rhythm


def build_reflection_analysis(convos: list[dict], you: dict) -> dict[str, Any]:
    examples: list[dict] = []
    monthly_counts: dict[str, int] = defaultdict(int)
    for c in convos:
        contact = c.get("contact", "[CONTACT_UNKNOWN]")
        for m in c.get("messages", []):
            if m.get("role") != "assistant":
                continue
            text = (m.get("content") or "").strip()
            if not text:
                continue
            sc = score_message(text)
            if sc.get("reflection", 0) > 0:
                ts = _safe_ts(m.get("timestamp"))
                if ts:
                    monthly_counts[_month_key(ts)] += 1
                if 30 <= len(text) <= 220 and len(examples) < 8:
                    examples.append({"contact": contact, "content": text})
    monthly = [{"label": k, "value": monthly_counts[k]} for k in sorted(monthly_counts)]
    return {
        "reflection_per_msg": you.get("reflection_per_msg", 0.0),
        "reflection_total": you.get("reflection", 0),
        "insight_score": round((you.get("causal_per_msg", 0) * 80) + (you.get("reflection_per_msg", 0) * 120), 1),
        "monthly_reflection": monthly,
        "examples": examples,
        "trend_label": ("uptrend" if len(monthly) >= 2 and monthly[-1]["value"] >= monthly[0]["value"] else "flat/mixed"),
    }


def build_values_analysis(you: dict, monthly: dict[str, dict[str, Any]]) -> dict[str, Any]:
    values = you.get("values", {}) or {}
    rows = [{"label": k, "value": int(v)} for k, v in sorted(values.items(), key=lambda kv: kv[1], reverse=True)]
    # coherence: if top 3 values dominate too strongly, identity may be narrow; too flat can mean diffuse.
    total = sum(values.values()) or 1
    shares = sorted([(v / total) for v in values.values()], reverse=True)
    top3 = sum(shares[:3]) if shares else 0.0
    coherence = max(0.0, 1.0 - abs(top3 - 0.62))  # heuristic sweet spot
    monthly_top = defaultdict(int)
    for month, agg in monthly.items():
        mv = agg.get("values", {})
        if mv:
            top = max(mv.items(), key=lambda kv: kv[1])[0]
            monthly_top[top] += 1
    return {
        "radar": rows,
        "coherence_score": _score_100(coherence),
        "top3_share": round(top3, 3),
        "monthly_top_values": [{"label": k, "value": v} for k, v in monthly_top.items()],
    }


def build_humor_analysis(you: dict, per_contact: dict[str, dict[str, Any]]) -> dict[str, Any]:
    humor = you.get("humor", {}) or {}
    total = sum(humor.values()) or 1
    breakdown = [{"label": k, "value": int(v)} for k, v in sorted(humor.items(), key=lambda kv: kv[1], reverse=True)]
    affiliative = humor.get("affiliative", 0) + humor.get("playful", 0)
    hostile = humor.get("aggressive", 0)
    health = _score_100(_clamp01((affiliative - hostile + 1) / max(1, total)))
    # per-contact humor intensity proxy from finalized per_contact metrics not containing humor
    return {
        "breakdown": breakdown,
        "humor_per_msg": round(total / max(1, you.get("messages", 1)), 3),
        "affiliative_share": round(affiliative / total, 3),
        "aggressive_share": round(hostile / total, 3),
        "humor_health_score": health,
    }


def build_actionability_analysis(convos: list[dict]) -> dict[str, Any]:
    commitments = 0
    checkins = 0
    permissioning = 0
    your_msgs = 0
    closure_hits = 0
    closures_total = 0
    for c in convos:
        msgs = [m for m in c.get("messages", []) if m.get("role") == "assistant"]
        if msgs:
            last = (msgs[-1].get("content") or "").lower()
            if any(p.search(last) for p in COMMITMENT_PATTERNS + CHECKIN_PATTERNS):
                closure_hits += 1
            closures_total += 1
        for m in msgs:
            your_msgs += 1
            text = m.get("content") or ""
            s = score_message(text)
            commitments += s.get("commitments", 0)
            checkins += s.get("checkins", 0)
            permissioning += s.get("permissioning", 0)
    return {
        "commitments_per_msg": round(commitments / max(1, your_msgs), 3),
        "checkins_per_msg": round(checkins / max(1, your_msgs), 3),
        "permissioning_per_msg": round(permissioning / max(1, your_msgs), 3),
        "closure_rate": round(closure_hits / max(1, closures_total), 3),
        "actionability_score": _score_100(
            _clamp01((commitments + checkins + permissioning) / max(1, your_msgs * 0.18))
        ),
    }


def build_portfolio_analysis(per_contact: dict[str, dict[str, Any]]) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    for contact, data in per_contact.items():
        y = data["you"]
        p = data["partner"]
        growth = (
            (y.get("reflection_per_msg", 0) * 2.0)
            + (y.get("causal_per_msg", 0))
            + (data.get("attunement_rate", 0))
            - (y.get("distortions_per_msg", 0))
        )
        energy = (
            y.get("valence_per_msg", 0)
            + (y.get("gratitude_per_msg", 0) * 2.0)
            - (y.get("profanity_per_msg", 0))
            - (y.get("defensiveness_per_msg", 0) * 2.0)
        )
        points.append({
            "contact": contact,
            "growth_score": round(growth, 3),
            "energy_score": round(energy, 3),
            "your_messages": y.get("messages", 0),
            "attunement_rate": data.get("attunement_rate", 0),
            "risk_score": round(
                y.get("distortions_per_msg", 0) + y.get("defensiveness_per_msg", 0) + (1 - data.get("attunement_rate", 0)),
                3,
            ),
        })
    points.sort(key=lambda r: r["risk_score"], reverse=True)
    return {
        "matrix_points": points,
        "top_risk_contacts": points[:5],
        "top_growth_contacts": sorted(points, key=lambda r: r["growth_score"], reverse=True)[:5],
    }


def build_shadow_analysis(you: dict) -> dict[str, Any]:
    shadow = you.get("shadow", {}) or {}
    rows = [{"label": k, "value": int(v)} for k, v in sorted(shadow.items(), key=lambda kv: kv[1], reverse=True)]
    total = sum(shadow.values())
    return {
        "themes": rows,
        "projection_intensity": round(total / max(1, you.get("messages", 1)), 3),
        "disclaimer": (
            "Shadow/projection signals are hypothesis prompts only. They can be false positives and should be used for gentle inquiry, not self-judgment."
        ),
    }


def build_philosophy_analysis(
    convos: list[dict],
    per_contact: dict[str, dict[str, Any]],
    you: dict[str, Any],
    attunement: float,
) -> dict[str, Any]:
    """Philosophical self-reflection metrics from observable language."""
    messages = max(1, you.get("messages", 0))
    purpose_ratio = _ratio(you.get("purpose", 0), you.get("pleasure", 0) + 1)
    responsibility_ratio = _ratio(you.get("responsibility", 0), you.get("victimhood", 0) + 1)
    control_ratio = _ratio(you.get("internal_control", 0), you.get("external_control", 0) + 1)
    humility_ratio = _ratio(you.get("epistemic_humility", 0), you.get("certainty", 0) + 1)
    authenticity_ratio = _ratio(you.get("authentic_self", 0), you.get("persona", 0) + 1)

    contact_styles: list[dict[str, Any]] = []
    for contact, data in per_contact.items():
        y = data.get("you", {})
        if y.get("messages", 0) < 5:
            continue
        contact_styles.append({
            "contact": contact,
            "messages": y.get("messages", 0),
            "persona_per_msg": y.get("persona_per_msg", 0),
            "authentic_self_per_msg": y.get("authentic_self_per_msg", 0),
            "vulnerability_per_msg": y.get("vulnerability_per_msg", 0),
            "avg_words": y.get("avg_words", 0),
            "authenticity_ratio": round(
                _ratio(y.get("authentic_self", 0), y.get("persona", 0) + 1),
                3,
            ),
        })

    authentic_rates = [r["authentic_self_per_msg"] for r in contact_styles]
    persona_rates = [r["persona_per_msg"] for r in contact_styles]

    def spread(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        return max(vals) - min(vals)

    style_variance = round((spread(authentic_rates) + spread(persona_rates)) / 2.0, 3)
    persona_rigidity = round(
        max(0.0, _clamp01(you.get("persona_per_msg", 0) / 0.08) - _clamp01(style_variance / 0.05)),
        3,
    )

    projection_examples: list[dict[str, str]] = []
    individuation_examples: list[dict[str, str]] = []
    aporia_examples: list[dict[str, str]] = []
    for c in convos:
        contact = c.get("contact", "[CONTACT_UNKNOWN]")
        for m in c.get("messages", []):
            if m.get("role") != "assistant":
                continue
            text = (m.get("content") or "").strip()
            if not text:
                continue
            s = score_message(text)
            if s.get("projection_judgment", 0) and len(projection_examples) < 5:
                projection_examples.append({"contact": contact, "content": text[:240]})
            if s.get("individuation", 0) and len(individuation_examples) < 5:
                individuation_examples.append({"contact": contact, "content": text[:240]})
            if s.get("aporia", 0) and len(aporia_examples) < 5:
                aporia_examples.append({"contact": contact, "content": text[:240]})

    jung_score = _score_100(
        0.35 * _clamp01(you.get("individuation_per_msg", 0) / 0.02)
        + 0.25 * _clamp01(authenticity_ratio / 1.5)
        + 0.20 * (1.0 - _clamp01(you.get("projection_judgment_per_msg", 0) / 0.08))
        + 0.20 * (1.0 - persona_rigidity)
    )
    existential_score = _score_100(
        0.35 * _clamp01(purpose_ratio / 1.5)
        + 0.25 * _clamp01(responsibility_ratio / 1.5)
        + 0.20 * _clamp01(you.get("authentic_connection_per_msg", 0) / 0.02)
        + 0.20 * _clamp01(attunement / 0.45)
    )
    stoic_mechanics_score = _score_100(
        0.35 * _clamp01(control_ratio / 1.5)
        + 0.30 * _clamp01(you.get("amor_fati_per_msg", 0) / 0.015)
        + 0.20 * _clamp01(you.get("negative_visualization_per_msg", 0) / 0.015)
        + 0.15 * (1.0 - _clamp01(you.get("catastrophic", 0) / messages / 0.08))
    )
    socratic_score = _score_100(
        0.45 * _clamp01(humility_ratio / 1.5)
        + 0.35 * _clamp01(you.get("aporia_per_msg", 0) / 0.015)
        + 0.20 * (1.0 - _clamp01(you.get("absolutist", 0) / messages / 0.10))
    )

    return {
        "summary": (
            "These are heuristic philosophy and self-reflection signals: Jungian "
            "integration, existential meaning and responsibility, Stoic control "
            "mechanics, and Socratic second-order thinking."
        ),
        "scores": [
            {"key": "jung", "label": "Jungian individuation", "score": jung_score},
            {"key": "existential", "label": "Existential agency", "score": existential_score},
            {"key": "stoic_mechanics", "label": "Stoic control mechanics", "score": stoic_mechanics_score},
            {"key": "socratic", "label": "Socratic humility", "score": socratic_score},
        ],
        "jungian": {
            "projection_index": you.get("projection_judgment_per_msg", 0),
            "persona_authentic_ratio": round(authenticity_ratio, 3),
            "persona_rigidity": persona_rigidity,
            "style_variance": style_variance,
            "individuation_per_msg": you.get("individuation_per_msg", 0),
            "top_contact_styles": sorted(contact_styles, key=lambda r: r["messages"], reverse=True)[:12],
            "projection_examples": projection_examples,
            "individuation_examples": individuation_examples,
        },
        "existential": {
            "will_to_meaning_ratio": round(purpose_ratio, 3),
            "purpose_per_msg": you.get("purpose_per_msg", 0),
            "pleasure_per_msg": you.get("pleasure_per_msg", 0),
            "authentic_connection_per_msg": you.get("authentic_connection_per_msg", 0),
            "freedom_responsibility_ratio": round(responsibility_ratio, 3),
            "victimhood_per_msg": you.get("victimhood_per_msg", 0),
            "responsibility_per_msg": you.get("responsibility_per_msg", 0),
        },
        "stoic": {
            "dichotomy_control_ratio": round(control_ratio, 3),
            "internal_control_per_msg": you.get("internal_control_per_msg", 0),
            "external_control_per_msg": you.get("external_control_per_msg", 0),
            "amor_fati_per_msg": you.get("amor_fati_per_msg", 0),
            "negative_visualization_per_msg": you.get("negative_visualization_per_msg", 0),
        },
        "socratic": {
            "aporia_per_msg": you.get("aporia_per_msg", 0),
            "epistemic_humility_ratio": round(humility_ratio, 3),
            "epistemic_humility_per_msg": you.get("epistemic_humility_per_msg", 0),
            "certainty_per_msg": you.get("certainty_per_msg", 0),
            "aporia_examples": aporia_examples,
        },
        "interpretation_guardrail": (
            "Treat spikes as journaling prompts, not diagnoses. Lexicon metrics "
            "miss sarcasm, quoted speech, and context."
        ),
    }


def _state_from_score(s: dict[str, Any]) -> str:
    state_values = {
        "ventral": s.get("ventral_vagal", 0),
        "sympathetic": s.get("sympathetic", 0),
        "dorsal": s.get("dorsal_vagal", 0),
    }
    state, value = max(state_values.items(), key=lambda kv: kv[1])
    return state if value > 0 else "neutral"


def _family_card(key: str, label: str, score: int, meaning: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "score": score,
        "meaning": meaning,
        "metrics": metrics,
    }


def build_polyvagal_analysis(convos: list[dict], you: dict[str, Any], partner: dict[str, Any]) -> dict[str, Any]:
    convergence = 0
    entrainment_sympathetic = 0
    entrainment_dorsal = 0
    exchanges = 0
    for c in convos:
        msgs = sorted(c.get("messages") or [], key=lambda m: _safe_ts(m.get("timestamp")) or 0)
        scored = [(m, score_message(m.get("content") or "")) for m in msgs]
        for i, (m, s) in enumerate(scored[:-1]):
            nxt, ns = scored[i + 1]
            if m.get("role") == nxt.get("role"):
                continue
            exchanges += 1
            before = _state_from_score(s)
            after = _state_from_score(ns)
            if after == "ventral" and before in {"sympathetic", "dorsal", "neutral"}:
                convergence += 1
            elif before == "sympathetic" and after == "sympathetic":
                entrainment_sympathetic += 1
            elif before == "dorsal" and after == "dorsal":
                entrainment_dorsal += 1

    activation_load = you.get("sympathetic_per_msg", 0) + you.get("dorsal_vagal_per_msg", 0)
    ventral_balance = _ratio(you.get("ventral_vagal", 0), you.get("sympathetic", 0) + you.get("dorsal_vagal", 0) + 1)
    ventral_score = _score_100(
        0.55 * _clamp01(you.get("ventral_vagal_per_msg", 0) / 0.35)
        + 0.30 * (1.0 - _clamp01(activation_load / 0.25))
        + 0.15 * _clamp01(you.get("sensory_awareness_per_msg", 0) / 0.08)
    )
    return {
        "summary": "Autonomic-state language proxies: ventral safety/social engagement, sympathetic mobilization, and dorsal shutdown.",
        "score": ventral_score,
        "ventral_balance": round(ventral_balance, 3),
        "state_rates": {
            "ventral_per_msg": you.get("ventral_vagal_per_msg", 0),
            "sympathetic_per_msg": you.get("sympathetic_per_msg", 0),
            "dorsal_per_msg": you.get("dorsal_vagal_per_msg", 0),
            "sensory_awareness_per_msg": you.get("sensory_awareness_per_msg", 0),
            "short_burst_per_msg": you.get("short_burst_per_msg", 0),
        },
        "co_regulation": {
            "exchange_count": exchanges,
            "ventral_convergence_rate": round(_ratio(convergence, exchanges), 3),
            "sympathetic_entrainment_rate": round(_ratio(entrainment_sympathetic, exchanges), 3),
            "dorsal_entrainment_rate": round(_ratio(entrainment_dorsal, exchanges), 3),
            "confidence": "experimental-low",
            "note": "Rule-based state transitions are noisy in short chat messages; use as a prompt, not a KPI.",
        },
        "partner_state_rates": {
            "ventral_per_msg": partner.get("ventral_vagal_per_msg", 0),
            "sympathetic_per_msg": partner.get("sympathetic_per_msg", 0),
            "dorsal_per_msg": partner.get("dorsal_vagal_per_msg", 0),
        },
    }


def build_ifs_analysis(you: dict[str, Any]) -> dict[str, Any]:
    protector_total = you.get("protector_manager", 0) + you.get("firefighter", 0)
    vulnerable_total = you.get("exile", 0)
    self_ratio = _ratio(you.get("self_energy", 0), protector_total + vulnerable_total + 1)
    score = _score_100(
        0.40 * _clamp01(you.get("self_energy_per_msg", 0) / 0.18)
        + 0.25 * _clamp01(you.get("parts_language_per_msg", 0) / 0.04)
        + 0.20 * _clamp01(self_ratio / 1.5)
        + 0.15 * (1.0 - _clamp01(you.get("self_criticism_per_msg", 0) / 0.04))
    )
    return {
        "summary": "IFS language proxies for multiplicity, protectors, exiles, and Self-energy.",
        "score": score,
        "self_to_parts_ratio": round(self_ratio, 3),
        "parts_density_per_msg": you.get("parts_language_per_msg", 0),
        "self_energy_per_msg": you.get("self_energy_per_msg", 0),
        "protector_manager_per_msg": you.get("protector_manager_per_msg", 0),
        "firefighter_per_msg": you.get("firefighter_per_msg", 0),
        "exile_per_msg": you.get("exile_per_msg", 0),
    }


def build_ancient_analysis(you: dict[str, Any]) -> dict[str, Any]:
    practice_density = (
        you.get("metta_per_msg", 0)
        + you.get("vipassana_per_msg", 0)
        + you.get("equanimity_per_msg", 0)
    )
    score = _score_100(
        0.35 * _clamp01(you.get("metta_per_msg", 0) / 0.22)
        + 0.35 * _clamp01(you.get("vipassana_per_msg", 0) / 0.08)
        + 0.30 * _clamp01(you.get("equanimity_per_msg", 0) / 0.10)
    )
    return {
        "summary": "Metta, Vipassana, and equanimity markers from local text patterns.",
        "score": score,
        "practice_density_per_msg": round(practice_density, 3),
        "metta_per_msg": you.get("metta_per_msg", 0),
        "vipassana_per_msg": you.get("vipassana_per_msg", 0),
        "equanimity_per_msg": you.get("equanimity_per_msg", 0),
    }


def build_flow_analysis(you: dict[str, Any]) -> dict[str, Any]:
    wu_wei_ratio = _ratio(you.get("wu_wei", 0), you.get("striving", 0) + 1)
    flow_score = _score_100(
        0.35 * _clamp01(wu_wei_ratio / 1.2)
        + 0.30 * _clamp01(you.get("flow_state_per_msg", 0) / 0.08)
        + 0.20 * _clamp01(you.get("autotelic_per_msg", 0) / 0.05)
        + 0.15 * (1.0 - _clamp01(you.get("striving_per_msg", 0) / 0.12))
    )
    return {
        "summary": "Wu-Wei, non-striving, and flow-state language proxies.",
        "score": flow_score,
        "wu_wei_to_striving_ratio": round(wu_wei_ratio, 3),
        "wu_wei_per_msg": you.get("wu_wei_per_msg", 0),
        "striving_per_msg": you.get("striving_per_msg", 0),
        "flow_state_per_msg": you.get("flow_state_per_msg", 0),
        "autotelic_per_msg": you.get("autotelic_per_msg", 0),
    }


def build_local_practice_analysis(
    convos: list[dict],
    you: dict[str, Any],
    partner: dict[str, Any],
    attunement: float,
) -> dict[str, Any]:
    polyvagal = build_polyvagal_analysis(convos, you, partner)
    ifs = build_ifs_analysis(you)
    ancient = build_ancient_analysis(you)
    flow = build_flow_analysis(you)

    act_flexibility = _score_100(
        0.35 * _clamp01(you.get("act_defusion_per_msg", 0) / 0.025)
        + 0.35 * _clamp01(you.get("act_values_action_per_msg", 0) / 0.025)
        + 0.20 * _clamp01(you.get("acceptance_per_msg", 0) / 0.04)
        + 0.10 * (1.0 - _clamp01(you.get("avoidance_fusion_per_msg", 0) / 0.04))
    )
    act = {
        "score": act_flexibility,
        "defusion_per_msg": you.get("act_defusion_per_msg", 0),
        "values_action_per_msg": you.get("act_values_action_per_msg", 0),
        "avoidance_fusion_per_msg": you.get("avoidance_fusion_per_msg", 0),
        "acceptance_per_msg": you.get("acceptance_per_msg", 0),
    }

    sdt_score = _score_100(
        0.34 * _clamp01(you.get("sdt_autonomy_per_msg", 0) / 0.30)
        + 0.33 * _clamp01(you.get("sdt_competence_per_msg", 0) / 0.12)
        + 0.33 * _clamp01(you.get("sdt_relatedness_per_msg", 0) / 0.30)
    )
    sdt = {
        "score": sdt_score,
        "autonomy_per_msg": you.get("sdt_autonomy_per_msg", 0),
        "competence_per_msg": you.get("sdt_competence_per_msg", 0),
        "relatedness_per_msg": you.get("sdt_relatedness_per_msg", 0),
    }

    perma_score = _score_100(
        0.20 * _clamp01(you.get("perma_positive_per_msg", 0) / 0.25)
        + 0.20 * _clamp01(you.get("perma_engagement_per_msg", 0) / 0.08)
        + 0.20 * _clamp01(you.get("perma_relationships_per_msg", 0) / 0.22)
        + 0.20 * _clamp01(you.get("perma_meaning_per_msg", 0) / 0.10)
        + 0.20 * _clamp01(you.get("perma_accomplishment_per_msg", 0) / 0.12)
    )
    perma = {
        "score": perma_score,
        "positive_per_msg": you.get("perma_positive_per_msg", 0),
        "engagement_per_msg": you.get("perma_engagement_per_msg", 0),
        "relationships_per_msg": you.get("perma_relationships_per_msg", 0),
        "meaning_per_msg": you.get("perma_meaning_per_msg", 0),
        "accomplishment_per_msg": you.get("perma_accomplishment_per_msg", 0),
    }

    dbt_score = _score_100(
        0.25 * _clamp01(you.get("dbt_assert_request_per_msg", 0) / 0.04)
        + 0.30 * _clamp01(you.get("dbt_give_per_msg", 0) / 0.12)
        + 0.25 * _clamp01(you.get("dbt_fast_per_msg", 0) / 0.04)
        + 0.20 * _clamp01(you.get("dbt_regulation_per_msg", 0) / 0.025)
    )
    dbt = {
        "score": dbt_score,
        "assert_request_per_msg": you.get("dbt_assert_request_per_msg", 0),
        "give_per_msg": you.get("dbt_give_per_msg", 0),
        "fast_per_msg": you.get("dbt_fast_per_msg", 0),
        "regulation_per_msg": you.get("dbt_regulation_per_msg", 0),
    }

    mi_ratio = _ratio(you.get("mi_change_talk", 0), you.get("mi_sustain_talk", 0) + 1)
    mi = {
        "score": _score_100(0.65 * _clamp01(mi_ratio / 2.0) + 0.35 * _clamp01(you.get("commitments_per_msg", 0) / 0.06)),
        "change_talk_per_msg": you.get("mi_change_talk_per_msg", 0),
        "sustain_talk_per_msg": you.get("mi_sustain_talk_per_msg", 0),
        "change_to_sustain_ratio": round(mi_ratio, 3),
    }

    nvc_score = _score_100(
        0.35 * _clamp01(you.get("nvc_observation_per_msg", 0) / 0.025)
        + 0.40 * _clamp01(you.get("nvc_need_request_per_msg", 0) / 0.025)
        + 0.25 * (1.0 - _clamp01(you.get("nvc_blame_eval_per_msg", 0) / 0.08))
    )
    nvc = {
        "score": nvc_score,
        "observation_per_msg": you.get("nvc_observation_per_msg", 0),
        "need_request_per_msg": you.get("nvc_need_request_per_msg", 0),
        "blame_eval_per_msg": you.get("nvc_blame_eval_per_msg", 0),
    }

    growth_ratio = _ratio(you.get("growth_mindset", 0), you.get("fixed_mindset", 0) + 1)
    growth_mindset = {
        "score": _score_100(0.70 * _clamp01(growth_ratio / 2.0) + 0.30 * _clamp01(you.get("growth_mindset_per_msg", 0) / 0.035)),
        "growth_mindset_per_msg": you.get("growth_mindset_per_msg", 0),
        "fixed_mindset_per_msg": you.get("fixed_mindset_per_msg", 0),
        "growth_to_fixed_ratio": round(growth_ratio, 3),
    }

    self_comp_ratio = _ratio(you.get("self_compassion", 0), you.get("self_criticism", 0) + 1)
    self_compassion = {
        "score": _score_100(0.60 * _clamp01(self_comp_ratio / 1.5) + 0.40 * (1.0 - _clamp01(you.get("self_criticism_per_msg", 0) / 0.04))),
        "self_compassion_per_msg": you.get("self_compassion_per_msg", 0),
        "self_criticism_per_msg": you.get("self_criticism_per_msg", 0),
        "compassion_to_criticism_ratio": round(self_comp_ratio, 3),
    }

    wisdom = _score_100(
        0.35 * (polyvagal["score"] / 100.0)
        + 0.20 * (ifs["score"] / 100.0)
        + 0.15 * (act["score"] / 100.0)
        + 0.15 * (ancient["score"] / 100.0)
        + 0.15 * ((self_compassion["score"] + nvc["score"] + dbt["score"]) / 300.0)
    )
    self_regulation = _score_100(
        0.35 * (dbt["score"] / 100.0)
        + 0.30 * _clamp01(you.get("equanimity_per_msg", 0) / 0.10)
        + 0.35 * (1.0 - _clamp01((you.get("sympathetic_per_msg", 0) + you.get("dorsal_vagal_per_msg", 0)) / 0.25))
    )
    meaningful_action = _score_100(
        0.35 * (act["score"] / 100.0)
        + 0.25 * (sdt["score"] / 100.0)
        + 0.25 * (perma["score"] / 100.0)
        + 0.15 * _clamp01(you.get("commitments_per_msg", 0) / 0.06)
    )
    relational_safety = _score_100(
        0.30 * (polyvagal["score"] / 100.0)
        + 0.20 * (nvc["score"] / 100.0)
        + 0.20 * _clamp01(you.get("dbt_give_per_msg", 0) / 0.12)
        + 0.30 * _clamp01((attunement + you.get("repair_per_msg", 0) * 5) / 0.70)
    )

    return {
        "summary": (
            "Offline, lexicon-based local practice metrics. These are behavioral "
            "language proxies, not diagnosis or treatment guidance."
        ),
        "composites": {
            "wisdom_integration_score": wisdom,
            "self_regulation_score": self_regulation,
            "meaningful_action_score": meaningful_action,
            "relational_safety_score": relational_safety,
        },
        "scorecards": [
            _family_card("polyvagal", "Polyvagal safety", polyvagal["score"], polyvagal["summary"], polyvagal["state_rates"]),
            _family_card("ifs", "IFS Self-energy", ifs["score"], ifs["summary"], {
                "parts_density_per_msg": ifs["parts_density_per_msg"],
                "self_energy_per_msg": ifs["self_energy_per_msg"],
                "self_to_parts_ratio": ifs["self_to_parts_ratio"],
            }),
            _family_card("ancient", "Ancient practice", ancient["score"], ancient["summary"], {
                "metta_per_msg": ancient["metta_per_msg"],
                "vipassana_per_msg": ancient["vipassana_per_msg"],
                "equanimity_per_msg": ancient["equanimity_per_msg"],
            }),
            _family_card("act", "ACT flexibility", act["score"], "Defusion, acceptance, and values-committed action.", act),
            _family_card("sdt", "Self-determination", sdt["score"], "Autonomy, competence, and relatedness motivation signals.", sdt),
            _family_card("perma", "PERMA wellbeing", perma["score"], "Positive emotion, engagement, relationships, meaning, and accomplishment.", perma),
            _family_card("dbt", "DBT skills", dbt["score"], "Assertive requests, validation, self-respect, and pause/regulation markers.", dbt),
            _family_card("nvc", "NVC clarity", nvc["score"], "Observation, feelings/needs/requests, and lower blame/evaluation.", nvc),
            _family_card("growth", "Growth mindset", growth_mindset["score"], "Learning orientation versus fixed-identity language.", growth_mindset),
            _family_card("self_compassion", "Self-compassion", self_compassion["score"], "Self-kindness versus self-criticism language.", self_compassion),
        ],
        "polyvagal_analysis": polyvagal,
        "ifs_analysis": ifs,
        "ancient_analysis": ancient,
        "flow_analysis": flow,
        "act_analysis": act,
        "sdt_analysis": sdt,
        "perma_analysis": perma,
        "dbt_analysis": dbt,
        "motivational_interviewing_analysis": mi,
        "nvc_analysis": nvc,
        "growth_mindset_analysis": growth_mindset,
        "self_compassion_analysis": self_compassion,
        "interpretation_guardrail": (
            "Use these as reflective prompts. Short texts, sarcasm, quoted speech, "
            "and context shifts can create false positives."
        ),
    }


def build_journaling_prompts(
    you: dict,
    partner: dict,
    attunement: float,
    recommendations: list[dict],
    portfolio: dict[str, Any],
    rhythm: dict[str, Any],
) -> dict[str, Any]:
    top_risk = portfolio.get("top_risk_contacts", [])
    worst_contact = top_risk[0]["contact"] if top_risk else "[CONTACT_UNKNOWN]"
    prompts = [
        "When I feel urgency in chat, what am I trying to protect?",
        f"What happens in my body before I jump to solutions with {worst_contact}?",
        "Where did I validate emotion before offering advice this week? Where did I skip it?",
        "Which repeated word (always, never, should, must) appeared most under stress, and what more precise word fits better?",
        "What boundary did I feel but not state early enough?",
        "What repair conversation am I postponing because it feels awkward?",
        "Where did humor create closeness, and where did it deflect vulnerability?",
        "Which relationship reliably brings out my best reflective self, and why?",
        "What do I control in tense exchanges: tone, pace, truth, repair, timing?",
        "If I had to improve one communication behavior by 10% this month, what would produce the biggest downstream benefit?",
    ]
    return {
        "prompts": prompts,
        "focus_recommendations": [r.get("title") for r in recommendations[:5]],
        "worst_contact_hint": worst_contact,
        "attunement_rate": attunement,
        "initiation_balance": rhythm.get("global_initiation_balance"),
    }


def _wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    phat = successes / n
    denom = 1 + (z * z) / n
    center = (phat + (z * z) / (2 * n)) / denom
    spread = (z * ((phat * (1 - phat) + (z * z) / (4 * n)) / n) ** 0.5) / denom
    return (max(0.0, center - spread), min(1.0, center + spread))


def _contact_delta_rows(convos: list[dict], min_messages: int = 25) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in convos:
        contact = c.get("contact", "[CONTACT_UNKNOWN]")
        msgs = [m for m in c.get("messages", []) if m.get("role") == "assistant"]
        msgs = sorted(msgs, key=lambda m: _safe_ts(m.get("timestamp")) or 0)
        if len(msgs) < min_messages:
            continue
        half = len(msgs) // 2
        early = msgs[:half]
        late = msgs[half:]
        if not early or not late:
            continue

        def avg(metric: str, arr: list[dict]) -> float:
            vals = [score_message(m.get("content") or "").get(metric, 0) for m in arr]
            return sum(vals) / max(1, len(vals))

        early_empathy = avg("empathy", early)
        late_empathy = avg("empathy", late)
        early_dist = avg("distortions", early)
        late_dist = avg("distortions", late)
        early_repair = avg("repair", early)
        late_repair = avg("repair", late)
        early_reflect = avg("reflection", early)
        late_reflect = avg("reflection", late)

        # ROI score: reward empathy/repair/reflection gains and distortion drops
        roi = (
            (late_empathy - early_empathy) * 2.0
            + (late_repair - early_repair) * 2.0
            + (late_reflect - early_reflect) * 1.5
            + (early_dist - late_dist) * 2.5
        )
        rows.append({
            "contact": contact,
            "messages": len(msgs),
            "delta_empathy": round(late_empathy - early_empathy, 4),
            "delta_distortions": round(late_dist - early_dist, 4),
            "delta_repair": round(late_repair - early_repair, 4),
            "delta_reflection": round(late_reflect - early_reflect, 4),
            "roi_delta_score": round(roi, 4),
        })
    rows.sort(key=lambda r: r["roi_delta_score"], reverse=True)
    return rows


def build_third_tier_analysis(
    convos: list[dict],
    per_contact: dict[str, dict[str, Any]],
    you: dict[str, Any],
    attunement_rate: float,
) -> dict[str, Any]:
    # 1) Longitudinal deltas by contact.
    deltas = _contact_delta_rows(convos)

    # 2) Confidence intervals for weak-sample caution.
    att_distress = sum(v.get("distress_episodes", 0) for v in per_contact.values())
    att_attuned = sum(v.get("attuned_responses", 0) for v in per_contact.values())
    att_lo, att_hi = _wilson_ci(att_attuned, max(1, att_distress))
    empathy_success = you.get("empathy", 0)
    empathy_n = you.get("messages", 0)
    emp_lo, emp_hi = _wilson_ci(empathy_success, max(1, empathy_n))
    repair_success = you.get("repair", 0)
    rep_lo, rep_hi = _wilson_ci(repair_success, max(1, empathy_n))

    confidence = [
        {
            "metric": "Attunement after distress",
            "point": round(attunement_rate, 4),
            "lower": round(att_lo, 4),
            "upper": round(att_hi, 4),
            "n": int(att_distress),
        },
        {
            "metric": "Empathy markers per message",
            "point": round(you.get("empathy_per_msg", 0.0), 4),
            "lower": round(emp_lo, 4),
            "upper": round(emp_hi, 4),
            "n": int(empathy_n),
        },
        {
            "metric": "Repair markers per message",
            "point": round(you.get("repair_per_msg", 0.0), 4),
            "lower": round(rep_lo, 4),
            "upper": round(rep_hi, 4),
            "n": int(empathy_n),
        },
    ]

    # 3) Top-5 weekly ROI actions.
    actions: list[dict[str, Any]] = []
    if you.get("repair_per_msg", 0) < 0.02:
        actions.append({
            "action": "Run one explicit repair within 24h after any tense exchange",
            "why": f"Repair rate is {you.get('repair_per_msg', 0):.3f}/msg (low).",
            "expected_uplift": "+0.01 to +0.03 repair/msg within 2-4 weeks",
            "effort": "low",
            "priority_score": 0.95,
        })
    if attunement_rate < 0.25:
        actions.append({
            "action": "Use the validate-ask-offer sequence for every distress message",
            "why": f"Attunement is {(attunement_rate * 100):.0f}%.",
            "expected_uplift": "+10 to +25 attunement points in 4 weeks",
            "effort": "medium",
            "priority_score": 0.93,
        })
    if you.get("distortions_per_msg", 0) > 0.10:
        actions.append({
            "action": "Precision swap for always/never/should language",
            "why": f"Distortions are {you.get('distortions_per_msg', 0):.3f}/msg.",
            "expected_uplift": "-0.02 to -0.06 distortions/msg",
            "effort": "low",
            "priority_score": 0.88,
        })
    if you.get("checkins_per_msg", 0) < 0.02:
        actions.append({
            "action": "Schedule one follow-up check-in for each emotionally loaded thread",
            "why": f"Check-in rate is {you.get('checkins_per_msg', 0):.3f}/msg.",
            "expected_uplift": "+0.01 to +0.03 checkins/msg; improved relational trust",
            "effort": "low",
            "priority_score": 0.82,
        })
    if you.get("permissioning_per_msg", 0) < 0.02:
        actions.append({
            "action": "Ask permission before giving advice ('want ideas or support?')",
            "why": f"Permissioning is {you.get('permissioning_per_msg', 0):.3f}/msg.",
            "expected_uplift": "Higher perceived empathy and lower defensiveness",
            "effort": "low",
            "priority_score": 0.79,
        })
    if you.get("reflection_per_msg", 0) < 0.05:
        actions.append({
            "action": "End 3 weekly conversations with one reflective sentence",
            "why": f"Reflection is {you.get('reflection_per_msg', 0):.3f}/msg.",
            "expected_uplift": "+0.02 to +0.05 reflection/msg",
            "effort": "medium",
            "priority_score": 0.72,
        })
    actions.sort(key=lambda a: a["priority_score"], reverse=True)

    return {
        "contact_deltas": deltas,
        "confidence_intervals": confidence,
        "top_roi_actions_weekly": actions[:5],
        "notes": "Confidence intervals are approximate Wilson intervals on event rates. Treat low-N metrics cautiously.",
    }
