"""
generate_dataset.py

Builds a synthetic "shared inbox" customer-support email dataset.

Why synthetic + templated (not scraped)?
  - No copyright/PII issues - safe to publish in a public repo.
  - We control ground truth: every email ships with a hand-authored
    `gold_reply` and a list of `key_points` the reply MUST address.
    That ground truth is what makes the evaluation system in
    evaluation/evaluate.py possible - without a reference reply and
    an explicit fact list, "accuracy" of a generated email is unmeasurable.
  - Randomized entities (names/orders/amounts/dates) + multiple tones
    per category give real variance, so the generator can't just
    memorize one fixed answer per category.

Run:
    python data/generate_dataset.py
Output:
    data/dataset.json
"""

import json
import random
from pathlib import Path

random.seed(42)  # reproducible dataset

NAMES = ["Priya Nair", "Daniel Ortiz", "Wei Zhang", "Fatima Khan", "Liam O'Connor",
         "Sofia Rossi", "Aiden Kim", "Grace Mensah", "Noah Fischer", "Mei Tanaka",
         "Carlos Vidal", "Amara Obi"]

PRODUCTS = ["Pro Plan subscription", "wireless keyboard (SKU-2291)", "noise-cancelling headphones",
            "annual license", "smart thermostat", "standing desk", "USB-C dock", "fitness tracker"]

def rid():
    return "ORD-" + str(random.randint(10000, 99999))

def amt():
    return f"${random.choice([19.99, 24.5, 49.99, 89.0, 129.99, 199.0, 12.75])}"

def days():
    return random.choice([3, 5, 7, 10, 14])

def date():
    return random.choice(["June 12", "June 20", "June 28", "July 1", "July 3"])

TONES = ["frustrated", "polite", "confused", "urgent"]

OPENERS = {
    "frustrated": ["This is honestly ridiculous.", "I'm really annoyed about this.", "I've had it with this issue."],
    "polite": ["Hope you're doing well!", "Thanks in advance for your help.", "Hi there,"],
    "confused": ["I'm not totally sure what happened here.", "Could you help me understand something?", "I'm a bit lost on this one."],
    "urgent": ["I need this resolved today.", "This is time-sensitive.", "Please treat this as urgent."],
}

CLOSERS = {
    "frustrated": ["Please fix this ASAP.", "I expect a real resolution this time."],
    "polite": ["Thanks so much!", "Appreciate your help as always."],
    "confused": ["Let me know what you think.", "Just trying to understand next steps."],
    "urgent": ["Please respond as soon as possible.", "Time is critical here."],
}

# Each category: subject template, body template, key_points template (facts reply must cover),
# and a gold_reply template that already models a good support-agent response.
CATEGORIES = {
    "refund_request": {
        "subject": "Refund for order {order}",
        "body": "{opener} I'd like a refund for my {product}, order {order}, purchased on {date}. "
                "The amount charged was {amount} and I no longer need it. {closer}",
        "key_points": ["acknowledge refund request", "reference order {order}", "state refund amount {amount}",
                        "give refund timeline"],
        "gold_reply": "Hi {name},\n\nThank you for reaching out, and I'm sorry the {product} didn't work out for you. "
                      "I've confirmed order {order} and processed a refund of {amount} back to your original payment method. "
                      "You should see it reflected within 5-7 business days.\n\nIs there anything else I can help with?\n\nBest,\nSupport Team",
    },
    "shipping_delay": {
        "subject": "Order {order} hasn't arrived",
        "body": "{opener} My {product} (order {order}) was supposed to arrive by {date} and it's now {days} days late. "
                "{closer}",
        "key_points": ["acknowledge the delay", "reference order {order}", "provide updated delivery estimate",
                        "apologize for inconvenience"],
        "gold_reply": "Hi {name},\n\nI'm sorry for the delay with order {order} - that's not the experience we want for you. "
                      "I've checked with our courier and your {product} is now expected within 2-3 business days. "
                      "I've also added a small credit to your account for the inconvenience.\n\nThanks for your patience,\nSupport Team",
    },
    "billing_issue": {
        "subject": "Unexpected charge of {amount}",
        "body": "{opener} I was charged {amount} for my {product} on {date} but I wasn't expecting that. "
                "Can you explain this charge? {closer}",
        "key_points": ["explain the charge", "reference amount {amount}", "reference date {date}",
                        "offer resolution if it was an error"],
        "gold_reply": "Hi {name},\n\nThanks for flagging this. I looked into the {amount} charge from {date} and can confirm "
                      "it corresponds to your {product} renewal. I've attached the invoice for your records. "
                      "If you'd like to cancel or change your plan going forward, I'm happy to help with that too.\n\nBest,\nSupport Team",
    },
    "account_access": {
        "subject": "Can't log into my account",
        "body": "{opener} I've been locked out of my account since {date} and the password reset email never arrives. "
                "{closer}",
        "key_points": ["acknowledge login issue", "provide concrete next step", "mention timeframe"],
        "gold_reply": "Hi {name},\n\nSorry for the trouble logging in. I've manually triggered a password reset email to your "
                      "registered address - please check spam/junk folders too. If it still doesn't arrive in the next 15 minutes, "
                      "reply here and I'll reset it directly from our end.\n\nBest,\nSupport Team",
    },
    "product_defect": {
        "subject": "{product} arrived damaged",
        "body": "{opener} The {product} from order {order} arrived damaged/not working. {closer}",
        "key_points": ["apologize for defect", "reference order {order}", "offer replacement or refund",
                        "provide next step"],
        "gold_reply": "Hi {name},\n\nI'm really sorry to hear the {product} from order {order} arrived damaged - that's "
                      "definitely not okay. I've queued a free replacement for you, no need to return the faulty unit. "
                      "It should ship within 24 hours.\n\nBest,\nSupport Team",
    },
    "cancellation_request": {
        "subject": "Cancel my {product}",
        "body": "{opener} I want to cancel my {product} effective immediately. {closer}",
        "key_points": ["confirm cancellation", "state effective date", "mention any refund/proration policy"],
        "gold_reply": "Hi {name},\n\nYour {product} has been cancelled effective {date}. You won't be charged again, and you'll "
                      "retain access until the end of the current billing period. Let me know if you'd like feedback on why "
                      "you're leaving - it helps us improve.\n\nBest,\nSupport Team",
    },
    "technical_support": {
        "subject": "{product} not syncing",
        "body": "{opener} My {product} stopped syncing with the app since {date}. {closer}",
        "key_points": ["acknowledge technical issue", "provide troubleshooting step", "offer escalation path"],
        "gold_reply": "Hi {name},\n\nThanks for the details. This usually happens after an app update - could you try "
                      "unpairing and re-pairing your {product} from Settings > Devices? If that doesn't fix it by {date}, "
                      "reply here and I'll escalate to our hardware team directly.\n\nBest,\nSupport Team",
    },
    "general_inquiry": {
        "subject": "Question about {product}",
        "body": "{opener} Can you tell me more about the {product} and whether it fits our team's needs? {closer}",
        "key_points": ["answer the question", "offer further help"],
        "gold_reply": "Hi {name},\n\nHappy to help! The {product} is built for growing teams and typically fits well if you're "
                      "looking for reliability and easy setup. I'm glad to hop on a quick call if that's useful, or share more "
                      "documentation - just let me know what's most helpful.\n\nBest,\nSupport Team",
    },
    "positive_feedback": {
        "subject": "Loving the {product}",
        "body": "{opener} Just wanted to say the {product} has been great, especially after your team helped with the setup "
                "on {date}. {closer}",
        "key_points": ["thank the customer", "acknowledge specific praise"],
        "gold_reply": "Hi {name},\n\nThank you so much for the kind words - it really made our day! I'll pass this along to the "
                      "team that helped with your setup. Please don't hesitate to reach out if you ever need anything else.\n\nBest,\nSupport Team",
    },
    "feature_request": {
        "subject": "Feature request for {product}",
        "body": "{opener} It would be great if the {product} supported better reporting/export options. {closer}",
        "key_points": ["acknowledge the request", "set expectation on roadmap", "thank for feedback"],
        "gold_reply": "Hi {name},\n\nThanks for the suggestion - better reporting/export for the {product} is genuinely useful "
                      "feedback. I've logged this with our product team for consideration in an upcoming release. I can't promise "
                      "a timeline yet, but I'll update you if it ships.\n\nBest,\nSupport Team",
    },
}


def fill(template, **kw):
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def build_example(idx, category):
    cfg = CATEGORIES[category]
    name = random.choice(NAMES)
    product = random.choice(PRODUCTS)
    order = rid()
    amount = amt()
    d = date()
    dy = days()
    tone = random.choice(TONES)
    opener = random.choice(OPENERS[tone])
    closer = random.choice(CLOSERS[tone])

    slots = dict(name=name, product=product, order=order, amount=amount,
                 date=d, days=dy, opener=opener, closer=closer)

    subject = fill(cfg["subject"], **slots)
    body = fill(cfg["body"], **slots)
    key_points = [fill(kp, **slots) for kp in cfg["key_points"]]
    gold_reply = fill(cfg["gold_reply"], **slots)

    return {
        "id": f"EM-{idx:03d}",
        "category": category,
        "tone": tone,
        "customer_name": name,
        "subject": subject,
        "body": body,
        "key_points": key_points,
        "gold_reply": gold_reply,
    }


def main(per_category=6):
    examples = []
    idx = 1
    for category in CATEGORIES:
        for _ in range(per_category):
            examples.append(build_example(idx, category))
            idx += 1
    random.shuffle(examples)

    out_path = Path(__file__).parent / "dataset.json"
    out_path.write_text(json.dumps(examples, indent=2), encoding="utf-8")
    print(f"Wrote {len(examples)} examples to {out_path}")


if __name__ == "__main__":
    main()
