import email
from email import policy
from email.parser import BytesParser
from pathlib import Path
from bs4 import BeautifulSoup


def parse_eml_file(eml_path: Path) -> dict:
    with eml_path.open('rb') as f:
        msg = BytesParser(policy=policy.default).parse(f)

    subject = str(msg.get('subject', '') or '')
    sender = str(msg.get('from', '') or '')
    receiver = str(msg.get('to', '') or '')

    texts = []
    attachments = []
    image_names = []

    for part in msg.walk():
        ctype = part.get_content_type()
        disposition = str(part.get('Content-Disposition', '')).lower()
        filename = part.get_filename()

        if filename:
            attachments.append(filename)
            if ctype.startswith('image/'):
                image_names.append(filename)

        if 'attachment' in disposition:
            continue

        if ctype == 'text/plain':
            try:
                texts.append(part.get_content())
            except Exception:
                pass
        elif ctype == 'text/html':
            try:
                html = part.get_content()
                soup = BeautifulSoup(html, 'lxml')
                texts.append(soup.get_text(separator=' ', strip=True))
            except Exception:
                pass

    body = ' '.join(t for t in texts if t)
    text_combined = f'{subject} {body}'.strip()

    return {
        'subject': subject,
        'from': sender,
        'to': receiver,
        'text': body,
        'text_combined': text_combined,
        'attachments': attachments,
        'images': image_names,
    }
