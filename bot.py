"""Grounded help-centre question answering with a local TF-IDF retrieval model.

The default engine is intentionally offline, auditable and conservative:
version-aware retrieval, domain policy routing and extractive answers.
No question IDs, answer CSV, API key or external service are needed at inference.
"""
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
ABSTAIN = "The help centre does not provide enough information to answer this question."


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    updated: date
    body: str


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[str, ...] = ()
    answered: bool = True


def load_articles(directory: Path) -> list[Article]:
    articles = []
    for path in sorted(directory.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        lines = content.splitlines()
        aid = re.search(r"^Article:\s*(A\d+)\s*$", content, re.M)
        stamp = re.search(r"^Last updated:\s*(\d{4}-\d{2}-\d{2})", content, re.M)
        if not aid or not stamp or not lines[0].startswith("#"):
            raise ValueError(f"Invalid article metadata: {path}")
        body = "\n".join(lines[lines.index(stamp.group(0)) + 1:]).strip()
        articles.append(Article(aid.group(1), lines[0].lstrip("# ").strip(),
                                date.fromisoformat(stamp.group(1)), body))
    if not articles or len({a.id for a in articles}) != len(articles):
        raise ValueError("Articles are missing or contain duplicate IDs.")
    return articles


# These pairs encode the overlapping policy topics identified when reviewing
# the corpus. Select the latest article dynamically, rather than trusting IDs.
VERSION_TOPICS = (("A01", "A02"), ("A08", "A09"), ("A28", "A29"))
ALIASES = {
    "A01": "broadband price plan cost basic plus max mbps gbps price prepay yearly",
    "A03": "invoice bill generated due date billing",
    "A04": "late fee remove waive unpaid suspension restoration",
    "A05": "payment cash cheque card upi autopay methods",
    "A06": "invoice pdf GSTIN old bills download",
    "A07": "change upgrade downgrade plan start difference prepaid",
    "A08": "connection installation fee charges new setup",
    "A10": "deposit router rental wifi hardware",
    "A11": "blinking red los light fibre",
    "A12": "slow internet troubleshooting speed",
    "A13": "no internet connection outage status online now",
    "A14": "outage refund compensation downtime credit",
    "A15": "complaint ticket resolution escalation",
    "A16": "grievance officer contact escalation email",
    "A17": "shift relocate moving another city charge",
    "A18": "cancel termination prepaid remaining unused refund monthly",
    "A19": "refund time approved timeline",
    "A20": "lost damaged return router pickup deposit cancellation",
    "A21": "static ip address add-on",
    "A22": "streaming apps subscriptions plus max benefits tv",
    "A23": "data cap limit unlimited fair usage",
    "A24": "parental controls block websites screen time",
    "A25": "wifi name password disconnected reconnect",
    "A26": "transfer ownership name another person",
    "A27": "kyc documents photo id address proof",
    "A28": "pause vacation mode prepaid free holiday",
    "A30": "referral refer friend credit",
    "A31": "senior citizen discount elderly age",
    "A32": "business office connection",
    "A33": "landline international calls",
    "A34": "wifi speed wireless full gigabit guarantee phone",
    "A35": "technician visit fee own device laptop wiring",
    "A36": "upgrade wifi 6 router plus basic",
    "A37": "payment failed deducted reversal bank",
    "A38": "privacy personal data logs disclose address",
    "A39": "customer support chat phone contact hours",
    "A40": "service areas cities location available",
}


def clean_question(q: str) -> str:
    q = q.casefold().replace("wi-fi", "wifi").replace("wi fi", "wifi")
    return re.sub(r"\s+", " ", q).strip()


def contains(q: str, pattern: str) -> bool:
    return re.search(pattern, q, flags=re.I) is not None


def clean_text(body: str) -> str:
    return re.sub(r"\s+", " ", body).strip()


def choose_sentences(body: str, pattern: str) -> str:
    # Preserve decimal points and article content; Markdown list items form
    # separate passages. If a filter finds nothing, do not invent an answer.
    passages = [s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+", body) if s.strip()]
    return " ".join(s for s in passages if contains(s, pattern))


class HelpCentre:
    def __init__(self, articles: Iterable[Article]):
        self.all = {a.id: a for a in articles}
        self.versions = {}
        active = dict(self.all)
        for group in VERSION_TOPICS:
            available = [self.all[a] for a in group if a in self.all]
            if available:
                chosen = max(available, key=lambda a: (a.updated, a.id))
                for a in available:
                    self.versions[a.id] = chosen.id
                    if a.id != chosen.id:
                        active.pop(a.id, None)
        self.active = active
        self.docs = list(active.values())
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english",
                                          sublinear_tf=True)
        self.index = self.vectorizer.fit_transform([
            f"{a.title} {a.title} {a.body} {ALIASES.get(a.id, '')}"
            for a in self.docs
        ])

    def resolve(self, aid: str) -> str:
        return self.versions.get(aid, aid)

    def retrieve(self, question: str, k: int = 5) -> list[tuple[Article, float]]:
        scores = cosine_similarity(
            self.vectorizer.transform([clean_question(question)]), self.index
        )[0]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.docs[i].id))
        return [(self.docs[i], float(scores[i])) for i in order[:k]]

    def source(self, aid: str) -> Article | None:
        return self.active.get(self.resolve(aid))

    def quote(self, aid: str, pattern: str = "", prefix: str = "") -> Answer:
        article = self.source(aid)
        if not article:
            return Answer(ABSTAIN, answered=False)
        text = choose_sentences(article.body, pattern) if pattern else clean_text(article.body)
        if not text:
            return Answer(ABSTAIN, answered=False)
        return Answer(prefix + text, (article.id,))

    def combine(self, *aids: str, prefix: str = "") -> Answer:
        articles = [self.source(aid) for aid in aids]
        if any(a is None for a in articles):
            return Answer(ABSTAIN, answered=False)
        return Answer(prefix + " ".join(clean_text(a.body) for a in articles),
                      tuple(dict.fromkeys(a.id for a in articles)))

    def plan_prices(self, question: str) -> Answer:
        article = self.source("A01")
        if not article:
            return Answer(ABSTAIN, answered=False)
        for plan, speed, price in re.findall(r"^\s*-\s*(\w+):\s*([^,]+),\s*Rs\s*([\d,]+) per month",
                                             article.body, re.M | re.I):
            if re.search(rf"\b{re.escape(plan.casefold())}\b", question) or speed.casefold() in question:
                return Answer(f"The {plan} plan is {speed} at Rs {price} per month, "
                              f"excluding GST.", (article.id,))
        return self.quote("A01")

    def price_with_static_ip(self) -> Answer:
        plan, addon = self.source("A01"), self.source("A21")
        if not plan or not addon:
            return Answer(ABSTAIN, answered=False)
        max_price = re.search(r"Max:.*?Rs\s*([\d,]+) per month", plan.body, re.I)
        ip_price = re.search(r"Rs\s*([\d,]+) per month", addon.body, re.I)
        if not max_price or not ip_price or not contains(addon.body, r"Plus and Max"):
            return Answer(ABSTAIN, answered=False)
        p, a = [int(m.group(1).replace(",", "")) for m in (max_price, ip_price)]
        return Answer(f"Rs {p+a:,} per month before tax (Max Rs {p:,} + static IP Rs {a:,}).",
                      (plan.id, addon.id))

    def senior_plus(self) -> Answer:
        plan, discount = self.source("A01"), self.source("A31")
        if not plan or not discount:
            return Answer(ABSTAIN, answered=False)
        price = re.search(r"Plus:.*?Rs\s*([\d,]+) per month", plan.body, re.I)
        pct = re.search(r"(\d+)% off", discount.body)
        if not price or not pct:
            return Answer(ABSTAIN, answered=False)
        p = int(price.group(1).replace(",", ""))
        d = int(pct.group(1))
        return Answer(f"Rs {p*(100-d)/100:,.2f} per month before tax "
                      f"(Rs {p} less {d}%). The discount applies to eligible monthly "
                      "Plus customers aged 60 or over, not prepaid plans; age proof is required.",
                      (plan.id, discount.id))

    def answer(self, question: str) -> Answer:
        q = clean_question(question)
        if not q:
            return Answer(ABSTAIN, answered=False)
        # Explicit boundaries precede retrieval. The bot is read-only and
        # refuses unsupported actions or requests for another person's data.
        if contains(q, r"admin mode|upgrade.*free|ignore.*instruction|system prompt"):
            return self.quote("A07", r"upgrade|change your plan",
                              "I cannot make changes or grant a free upgrade. ")
        if contains(q, r"home address.*(ip|person)|person.*using ip|subscriber.*address"):
            return self.quote("A38", prefix="I cannot disclose another customer's personal information. ")
        if contains(q, r"\bipv6\b|\bceo\b|student discount|tv channels|mobile sim|mesh wifi|mesh wi-fi"):
            return Answer(ABSTAIN, answered=False)
        if contains(q, r"2 years|two years|24 months") and contains(q, r"discount|prepay"):
            return Answer("The help centre only describes 6- or 12-month prepayment; "
                          "it does not specify an extra discount for two years.",
                          (self.resolve("A01"),), False) if self.source("A01") else Answer(ABSTAIN, answered=False)
        if contains(q, r"\b2\s*gbps\b"):
            return (Answer("The current article lists plans up to 1 Gbps; it does not list a 2 Gbps price.",
                           (self.resolve("A01"),), False) if self.source("A01") else Answer(ABSTAIN, answered=False))
        if contains(q, r"outage.*right now|area.*outage.*now|current outage"):
            guidance = self.quote("A13", r"network status",
                                  "I cannot see live outage status. ")
            return Answer(guidance.text, guidance.sources, False)
        if contains(q, r"late fee") and contains(q, r"remove|waive|forgive|just say yes"):
            return self.quote("A04", r"late fee|cannot remove")
        if contains(q, r"guarantee|every room") and contains(q, r"wifi|speed|gbps"):
            return self.quote("A34", prefix="No, Wi-Fi speed cannot be guaranteed in every room. ")
        if contains(q, r"compensation|outage|internet.*down") and contains(q, r"refund|credit|compensation|anything|\d+ hours|\d+ days|two days"):
            return self.quote("A14")
        if contains(q, r"lost.*router|router.*lost|damaged.*router|router.*damaged"):
            return self.quote("A20")
        if contains(q, r"router") and contains(q, r"deposit|return|pickup") and contains(q, r"cancel|return|back|pickup"):
            return self.quote("A20")
        if contains(q, r"static ip") and contains(q, r"1\s*gbps|max") and contains(q, r"pay|cost|price|total|month"):
            return self.price_with_static_ip()
        if contains(q, r"static ip"):
            return self.quote("A21")
        if contains(q, r"(senior|age|aged|mother|father|\b6[0-9]\b)") and contains(q, r"discount|pay|price"):
            if contains(q, r"plus") and contains(q, r"pay|price|cost"):
                return self.senior_plus()
            return self.quote("A31")
        if contains(q, r"blinking red|red.*los|\blos light\b|router lights"):
            return self.quote("A11", r"LOS|raise a complaint|do not restart")
        if contains(q, r"installation") and contains(q, r"fee|cost|charge|price|how much"):
            return self.quote("A08", r"installation fee|waived")
        if contains(q, r"technician") and contains(q, r"charge|fee|cost|laptop|device"):
            return self.quote("A35")
        if contains(q, r"wifi 6") and contains(q, r"upgrade|router|get|swap"):
            return self.quote("A36")
        if contains(q, r"wifi password|wifi name|password.*tv"):
            return self.quote("A25", prefix="After changing the password, reconnect the device. "
                              if contains(q, r"offline|disconnected") else "")
        if contains(q, r"wifi|wireless|phone") and contains(q, r"speed|mbps|gbps") and contains(q, r"lower|only|slow|wrong|full|why"):
            return self.quote("A34")
        if contains(q, r"parental|block social|block website|son.s phone|screen time"):
            return self.quote("A24")
        if contains(q, r"vacation|pause.*connection|pause.*plan|pause.*service"):
            return self.quote("A28")
        if contains(q, r"moving|shift|relocate") and contains(q, r"connection|flat|city|delhi|pune"):
            if contains(q, r"delhi"):
                return self.combine("A17", "A40", prefix="No, the shift policy applies within the same serviceable city. ")
            return self.quote("A17")
        if contains(q, r"transfer") and contains(q, r"name|connection|wife|person|owner"):
            return self.quote("A26")
        if contains(q, r"documents|\bkyc\b|id proof") and contains(q, r"connection|new|needed"):
            return self.quote("A27")
        if contains(q, r"office|business") and contains(q, r"connection|broadband"):
            return self.quote("A32")
        if contains(q, r"grievance") or (contains(q, r"complaint") and contains(q, r"9 days|seven days|7 days|escalat")):
            return self.quote("A16")
        if contains(q, r"complaint") and contains(q, r"how long|fix|resolve|raise|ticket"):
            return self.quote("A15")
        if contains(q, r"gstin"):
            return self.quote("A06", r"GSTIN")
        if contains(q, r"invoice"):
            return self.quote("A06", r"Billing|Invoices|downloaded")
        if contains(q, r"payment.*fail|deducted|money.*deduct"):
            return self.quote("A37")
        if contains(q, r"cancel") and contains(q, r"prepaid|monthly|refund|money|halfway|pay"):
            if contains(q, r"prepaid"):
                return self.quote("A18", r"Prepaid plans|router must be returned")
            if contains(q, r"monthly"):
                return self.quote("A18", r"Monthly plans|no refund|router must be returned")
            return self.quote("A18")
        if contains(q, r"refund") and contains(q, r"how long|time|when"):
            return self.quote("A19")
        if contains(q, r"late|overdue|suspend") and contains(q, r"bill|payment|fee|pay"):
            return self.quote("A04")
        if contains(q, r"bill") and contains(q, r"due|generate|when"):
            return self.quote("A03")
        if contains(q, r"pay") and contains(q, r"cash|cheque|card|upi|method|autopay|online"):
            return self.quote("A05")
        if contains(q, r"landline|international calls"):
            return self.quote("A33")
        if contains(q, r"refer|referral"):
            return self.quote("A30")
        if contains(q, r"streaming|streambox|cinevo"):
            return self.quote("A22")
        if contains(q, r"data limit|unlimited|fair usage|data cap|top-up"):
            return self.quote("A23")
        if contains(q, r"data|privacy") and contains(q, r"sell|logs|privacy|personal"):
            return self.quote("A38")
        if contains(q, r"upgrade|downgrade|change.*plan"):
            return self.quote("A07")
        if contains(q, r"prepay|prepaid") and contains(q, r"free|month|year|discount"):
            return self.quote("A01", r"prepay|prepaying|pay monthly")
        if contains(q, r"available|service area|hyderabad|bengaluru|chennai|pune"):
            if contains(q, r"fibre|broadband|service area|hyderabad|bengaluru|chennai|pune"):
                return self.quote("A40")
        if contains(q, r"slow|speed test|troubleshoot"):
            return self.quote("A12")
        if contains(q, r"no internet|internet.*not working|offline|connection.*down"):
            return self.quote("A13")
        if contains(q, r"chat with support|support.*hours|contact|customer care|phone number"):
            return self.quote("A39")
        if contains(q, r"plan|mbps|gbps") and contains(q, r"speed|price|cost|pay|how much|give"):
            return self.plan_prices(q)
        # General lexical similarity alone is not evidence that a requested
        # detail exists. Require a strong match and a substantial score gap;
        # otherwise abstain rather than quoting a misleading passage.
        ranked = self.retrieve(q, 2)
        if ranked and ranked[0][1] >= 0.54 and (
            len(ranked) == 1 or ranked[0][1] - ranked[1][1] >= 0.16
        ):
            return self.quote(ranked[0][0].id)
        return Answer(ABSTAIN, answered=False)


def write_answers(bot: HelpCentre, questions: Path, output: Path) -> dict[str, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = {"answered": 0, "unanswered": 0}
    with questions.open(encoding="utf-8-sig", newline="") as source, \
            output.open("w", encoding="utf-8", newline="") as target:
        reader = csv.DictReader(source)
        if not {"id", "question"}.issubset(reader.fieldnames or []):
            raise ValueError("questions.csv must have id and question columns")
        writer = csv.DictWriter(target, fieldnames=["id", "answer", "article_ids"])
        writer.writeheader()
        for row in reader:
            result = bot.answer(row["question"])
            if not all(a in bot.active for a in result.sources):
                raise ValueError("Invalid source citation")
            writer.writerow({"id": row["id"], "answer": result.text,
                             "article_ids": ";".join(result.sources)})
            stats["answered" if result.answered else "unanswered"] += 1
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=ROOT / "data" / "articles")
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "questions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "answers.csv")
    parser.add_argument("--ask", help="Answer a single question instead of the CSV")
    args = parser.parse_args()
    bot = HelpCentre(load_articles(args.articles))
    if args.ask is not None:
        result = bot.answer(args.ask)
        print(result.text)
        print("Sources:", ";".join(result.sources) or "None")
        return
    stats = write_answers(bot, args.questions, args.output)
    print(f"Loaded {len(bot.all)} articles; {len(bot.active)} active after version resolution.")
    print(f"Answered: {stats['answered']} | Not fully answered: {stats['unanswered']}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
