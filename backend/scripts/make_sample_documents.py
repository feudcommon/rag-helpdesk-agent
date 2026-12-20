"""Generates the three fictional NovaNet sample documents (TXT, DOCX, PDF).

Run from the backend folder:  uv run python -m scripts.make_sample_documents
Output goes to ../data/sample_documents/. The documents are fictional and exist only to
demonstrate and evaluate the RAG pipeline.
"""

from pathlib import Path

from docx import Document
from fpdf import FPDF

OUT = Path(__file__).resolve().parents[2] / "data" / "sample_documents"

FAQ = """NovaNet Home Internet - Frequently Asked Questions

ACCOUNT AND LOGIN

Q: How do I reset my account password?
A: Go to the NovaNet account portal and select "Forgot password". Enter the email address on your account and we will send a reset link. The link expires after 30 minutes. If it expires, request a new one.

Q: How do I change the email address on my account?
A: Sign in to the account portal, open Profile, and select Edit email. You must confirm the change using a code sent to your old email address.

Q: Can I have more than one user on my account?
A: Yes. The account owner can add up to 4 additional users under Profile > Household members. Additional users can view invoices but cannot cancel service.

PLANS AND PRICING

Q: What plans does NovaNet offer?
A: NovaNet offers three plans. Basic is 100 Mbps for $29.99 per month. Plus is 500 Mbps for $49.99 per month. Gigabit is 1000 Mbps for $69.99 per month.

Q: Is there a data cap?
A: The Basic plan includes 1 TB of data per month. After 1 TB, speeds are reduced to 10 Mbps until your next billing date. The Plus and Gigabit plans have unlimited data.

Q: Is there an installation fee?
A: Standard professional installation costs $50. The fee is waived if you sign a 12-month contract. Self-installation using the NovaNet Hub X2 starter kit is free.

Q: How do I upgrade or downgrade my plan?
A: Plan changes can be made in the account portal under Plans. Upgrades take effect immediately. Downgrades take effect at the start of your next billing cycle.

Q: Can I get a static IP address?
A: Yes. A static IPv4 address is available as an add-on for $5 per month on any plan.

BILLING

Q: When will I receive my invoice?
A: Invoices are emailed on the first day of every month. Payment is due within 14 days of the invoice date.

Q: What happens if I pay late?
A: A late fee of $5 is applied if payment is not received within 14 days of the invoice date. Service may be suspended after 30 days of non-payment.

Q: Which payment methods are accepted?
A: We accept Visa, Mastercard, American Express, and direct bank debit. Cash payments are not accepted.

Q: How do I get a credit for an outage?
A: If your service is down for more than 4 hours, you are eligible for a prorated credit. Request it in the account portal under Billing > Outage credit within 30 days of the outage.

SUPPORT

Q: How can I contact support?
A: Phone support is available every day from 8am to 10pm at 1-800-555-0142. Live chat in the account portal is available 24 hours a day, 7 days a week.

Q: How do I book a technician visit?
A: Open the account portal, select Support > Book a visit, and choose an available time slot. Visits are free if the fault is on NovaNet equipment or lines. If the problem is with your own equipment, a $60 call-out fee applies.

MOVING AND CANCELLING

Q: I am moving house. Can I take my service with me?
A: Yes. Request a service transfer at least 10 business days before your move. A transfer fee of $25 applies.

Q: How do I cancel my service?
A: Cancel in the account portal under Plans > Cancel service, or call support. There is no fee to cancel after your contract ends. Cancelling during a contract carries an early termination fee, described in the NovaNet Customer Policies document.

WI-FI AND EQUIPMENT

Q: What is my default Wi-Fi name and password?
A: Both are printed on the label on the underside of your NovaNet Hub X2. The network name looks like NovaNet-A1B2.

Q: How often does the router update its software?
A: The NovaNet Hub X2 installs firmware updates automatically at 3am local time. You do not need to do anything.
"""

GUIDE_PARAS = [
    ("h1", "NovaNet Hub X2 - Troubleshooting Guide"),
    (
        "p",
        "This guide helps you diagnose and fix common problems with your NovaNet Hub X2 router and your internet connection. Work through the sections in order.",
    ),
    ("h2", "1. Check the lights first"),
    (
        "p",
        "The status lights on the front of the Hub X2 show what is wrong. The table below explains each light.",
    ),
    (
        "table",
        [
            ["Light", "State", "Meaning"],
            ["Power", "Solid green", "The router is on and working normally."],
            ["Power", "Blinking amber", "The router is starting up. Wait up to 3 minutes."],
            ["Internet", "Solid green", "Connected to the NovaNet network."],
            ["Internet", "Blinking red", "No signal from NovaNet. See error ERR-4012 below."],
            ["Wi-Fi", "Solid blue", "Wi-Fi is on and working."],
            [
                "Wi-Fi",
                "Off",
                "Wi-Fi is turned off. Press the Wi-Fi button on the side for 2 seconds.",
            ],
        ],
    ),
    ("h2", "2. Restart the router"),
    (
        "p",
        "Most problems are fixed by a simple restart. Unplug the power cable from the back of the router, wait 30 seconds, then plug it back in. Wait 3 minutes for all lights to settle before testing your connection.",
    ),
    ("h2", "3. Factory reset the router"),
    (
        "p",
        "Use a factory reset only if a restart does not help, because it erases your custom Wi-Fi name, password and settings. To reset the router, hold the reset button on the back for 10 seconds until all lights blink. Release the button and wait 5 minutes. The router will return to the default Wi-Fi name and password printed on the label underneath it.",
    ),
    ("h2", "4. Error codes"),
    ("p", "If the admin page or the NovaNet app shows an error code, find it in the table below."),
    (
        "table",
        [
            ["Code", "Problem", "What to do"],
            [
                "ERR-4012",
                "No WAN signal",
                "Check that the coaxial cable is screwed in tightly at both the wall and the router. Replace the cable if it is damaged. If the Internet light is still blinking red after 10 minutes, contact support.",
            ],
            [
                "ERR-5003",
                "Authentication failed",
                "The router is not activated on your account. Sign in to the account portal, go to Equipment, and select Activate device.",
            ],
            [
                "ERR-6101",
                "DNS failure",
                "Your connection is up but websites do not load. Restart the router. If the error remains, set your device DNS to 1.1.1.1 temporarily and contact support.",
            ],
            [
                "ERR-7000",
                "Firmware update failed",
                "Do not unplug the router. Wait 15 minutes and restart it. If the error returns, contact support to arrange a replacement.",
            ],
        ],
    ),
    ("h2", "5. Slow Wi-Fi"),
    (
        "p",
        "To get the best speed, place the router in a central, open location, off the floor and away from microwaves, cordless phones and thick walls. For an accurate speed test, connect a computer to the router with an Ethernet cable, because Wi-Fi speeds are lower than your plan speed. Switch devices to the 5 GHz network named NovaNet-5G where possible.",
    ),
    ("h2", "6. Wi-Fi keeps disconnecting"),
    (
        "p",
        "Intermittent disconnections are often caused by interference or an overloaded channel. Log in to the router admin page at 192.168.1.1, open Wi-Fi settings, and set the channel to Auto. Make sure the router has the latest firmware, which installs automatically at 3am. If drops continue, book a technician visit through the account portal.",
    ),
    ("h2", "7. When to contact support"),
    (
        "p",
        "Contact NovaNet support on 1-800-555-0142 (8am to 10pm daily) or use live chat in the account portal (24/7) if the Internet light stays red after a restart, if you see error ERR-7000 twice, or if the router overheats or smells of burning. Unplug the router immediately if it smells of burning.",
    ),
]

POLICY_SECTIONS = [
    (
        "1. Service Level Agreement",
        "NovaNet guarantees 99.9 percent network availability, measured monthly. If your service is down for more than 4 consecutive hours, you are entitled to a credit equal to one day of your monthly fee for each full 4-hour period of outage, up to a maximum of 7 days per month. Credits must be requested within 30 days of the outage. Scheduled maintenance announced at least 48 hours in advance is not counted as an outage.",
    ),
    (
        "2. Money-Back Guarantee and Refunds",
        "New customers may cancel within 30 days of activation for a full refund of monthly service fees. The installation fee is non-refundable unless the installation was never completed. Rental equipment, including the NovaNet Hub X2, must be returned within 14 days of cancellation. Equipment that is not returned in that period will be charged at $120. Refunds are issued to the original payment method within 10 business days.",
    ),
    (
        "3. Contract Terms and Early Termination",
        "Contracts run for 12 or 24 months. If you cancel during a contract, an early termination fee of $10 per remaining month applies, up to a maximum of $120. No fee applies if you cancel after the contract ends, if you move to an address NovaNet cannot serve, or if NovaNet fails to resolve a service fault within 14 days of your report.",
    ),
    (
        "4. Fair Use and Data Policy",
        "The Basic plan includes 1 TB of data per month. After 1 TB, speeds are reduced to 10 Mbps until the next billing date. Plus and Gigabit plans are unlimited, but NovaNet may slow accounts that use the service in a way that harms other customers, after sending a warning notice. Running public servers or reselling the connection is not permitted on residential plans.",
    ),
    (
        "5. Acceptable Use",
        "You must not use the service for illegal activity, to send unsolicited bulk email, to distribute malware, or to attempt to gain unauthorised access to other systems. NovaNet may suspend service immediately for serious breaches and will give 7 days notice for minor breaches.",
    ),
    (
        "6. Privacy and Data Retention",
        "NovaNet collects the account, billing and connection information needed to provide the service. Connection logs are kept for 12 months and then deleted. NovaNet does not sell personal data to third parties. You can request a copy of your data or ask for it to be deleted by emailing privacy@novanet.example. Deletion requests are completed within 30 days, except for records the law requires NovaNet to keep.",
    ),
    (
        "7. Equipment Care and Replacement",
        "Rental equipment remains the property of NovaNet. Faulty equipment is replaced free of charge when the fault is not caused by misuse. Damage caused by liquids, physical impact, or unauthorised modification is charged at the replacement cost of $120. Always use the power adapter supplied with the router.",
    ),
]


def make_docx() -> None:
    doc = Document()
    for kind, content in GUIDE_PARAS:
        if kind == "h1":
            doc.add_heading(content, level=1)
        elif kind == "h2":
            doc.add_heading(content, level=2)
        elif kind == "p":
            doc.add_paragraph(content)
        else:
            table = doc.add_table(rows=len(content), cols=len(content[0]))
            table.style = "Table Grid"
            for r, row in enumerate(content):
                for c, value in enumerate(row):
                    table.cell(r, c).text = value
    doc.save(str(OUT / "novanet_router_troubleshooting.docx"))


class PolicyPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "I", 9)
        self.cell(0, 6, "NovaNet Customer Policies - Version 3.2", align="R")
        self.ln(10)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "I", 9)
        self.cell(0, 6, f"Page {self.page_no()} of {{nb}}", align="C")


def make_pdf() -> None:
    pdf = PolicyPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "NovaNet Customer Policies", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(
        0,
        6,
        "This document sets out the policies that apply to all NovaNet residential customers. It is fictional and is used only to demonstrate a retrieval-augmented helpdesk.",
    )
    pdf.ln(4)
    for index, (title, body) in enumerate(POLICY_SECTIONS):
        if index in (3, 5):  # force a few page breaks so citations show different page numbers
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, body)
        pdf.ln(4)
    pdf.output(str(OUT / "novanet_customer_policies.pdf"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "novanet_faq.txt").write_text(FAQ, encoding="utf-8")
    make_docx()
    make_pdf()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:45s} {f.stat().st_size:>7,d} bytes")
