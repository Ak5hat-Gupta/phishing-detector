"""
Synthetic email dataset generator.

Produces a realistic, labelled corpus of phishing and legitimate emails so the
project is fully runnable without downloading an external dataset. Each row has
the raw email `text` and a `label` (1 = phishing, 0 = safe/legitimate).

If you have your own corpus, drop a CSV with `text,label` columns at
data/emails.csv and skip this script -- train.py will use whatever is there.
"""

import csv
import random
from pathlib import Path

RNG = random.Random(42)

# --- Building blocks -------------------------------------------------------

PHISH_SUBJECTS = [
    "URGENT: Your account has been suspended",
    "Action Required: Verify your identity now",
    "Your payment could not be processed",
    "Security Alert: Unusual sign-in detected",
    "You have won a $1,000 gift card!",
    "Final Notice: Account will be closed",
    "Confirm your password immediately",
    "Your package delivery failed - update details",
    "Tax refund pending - claim now",
    "Your mailbox is almost full - upgrade required",
]

PHISH_BODIES = [
    "Dear customer, we detected unusual activity on your account. "
    "You must verify your details within 24 hours or your account will be permanently suspended. "
    "Click here to confirm: {url}",
    "Congratulations! You have been selected to receive a free reward. "
    "To claim your prize, log in using the secure link below: {url}. Offer expires today!",
    "We were unable to process your recent payment. Please update your billing information "
    "immediately to avoid service interruption: {url}",
    "Your password has expired. For your security, reset it now by visiting {url} "
    "and entering your current credentials.",
    "This is the final notice regarding your account. Failure to verify your identity at {url} "
    "will result in permanent closure. Act now.",
    "Our records show your delivery is on hold. Confirm your address and pay the {fee} customs fee here: {url}",
    "You are eligible for a tax refund of {amount}. Submit your bank details through the official portal: {url}",
    "Your email storage is full. Upgrade for free by re-validating your login at {url} within 48 hours.",
]

PHISH_URLS = [
    "http://secure-verify-account.ru/login",
    "http://192.168.44.9/update-billing",
    "https://paypa1-support.com/confirm",
    "http://appleid.apple.com.verify-signin.co/auth",
    "https://bit.ly/3xPhsh9",
    "http://amaz0n-security-check.net/account",
    "https://account-update.g00gle.com/reset",
    "http://free-giftcard-rewards.info/claim",
]

LEGIT_SUBJECTS = [
    "Meeting notes from today's standup",
    "Your Amazon order has shipped",
    "Invoice #4821 for March",
    "Re: Lunch on Friday?",
    "Weekly newsletter: product updates",
    "Your monthly account statement is ready",
    "Project deadline moved to next week",
    "Welcome to the team!",
    "Reminder: dentist appointment tomorrow",
    "Photos from the weekend trip",
]

LEGIT_BODIES = [
    "Hi team, thanks for joining the standup. Here is a quick summary of what we discussed "
    "and the action items for this week. Let me know if I missed anything.",
    "Your order has shipped and is expected to arrive on Thursday. You can track your package "
    "any time from your orders page: {url}",
    "Please find attached the invoice for last month. Payment is due within 30 days. "
    "Reach out if you have any questions about the line items.",
    "Sounds good! Friday works for me. Let's meet at the usual place around noon. "
    "Looking forward to catching up.",
    "Here are this week's product updates, including the new dashboard and a few bug fixes. "
    "Read the full changelog here: {url}",
    "Your monthly statement is now available in your account. Log in whenever is convenient "
    "to review your recent activity: {url}",
    "Quick heads up that the project deadline has shifted to next Wednesday. "
    "I've updated the shared calendar accordingly.",
    "Welcome aboard! We're excited to have you. Your onboarding schedule is attached "
    "and your buddy will reach out shortly.",
    "Just a friendly reminder about your appointment tomorrow at 10am. "
    "Reply to this email if you need to reschedule.",
    "Had a great time this weekend! I've uploaded the photos to the shared album: {url}",
]

LEGIT_URLS = [
    "https://www.amazon.com/orders",
    "https://github.com/yourteam/project",
    "https://calendar.google.com/",
    "https://photos.google.com/share/album",
    "https://dashboard.company.com/changelog",
    "https://mybank.com/statements",
]

FEES = ["$1.99", "$2.50", "$3.00"]
AMOUNTS = ["$540.00", "$1,200.00", "$318.75"]


def _fill(template: str, urls: list[str]) -> str:
    return template.format(
        url=RNG.choice(urls),
        fee=RNG.choice(FEES),
        amount=RNG.choice(AMOUNTS),
    )


def make_email(is_phish: bool) -> str:
    if is_phish:
        subject = RNG.choice(PHISH_SUBJECTS)
        body = _fill(RNG.choice(PHISH_BODIES), PHISH_URLS)
    else:
        subject = RNG.choice(LEGIT_SUBJECTS)
        body = _fill(RNG.choice(LEGIT_BODIES), LEGIT_URLS)
    return f"Subject: {subject}\n\n{body}"


def build(n_per_class: int = 400) -> list[tuple[str, int]]:
    rows = [(make_email(True), 1) for _ in range(n_per_class)]
    rows += [(make_email(False), 0) for _ in range(n_per_class)]
    RNG.shuffle(rows)
    return rows


def main() -> None:
    out = Path(__file__).parent / "data" / "emails.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = build()
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} emails to {out}")


if __name__ == "__main__":
    main()
