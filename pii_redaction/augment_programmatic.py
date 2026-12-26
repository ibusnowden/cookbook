"""
Programmatically synthesize verified, exact-offset DevSecOps secrets, realistic
.env / log / stack-trace snippets, and clean zero-PII hard-negative documents
(version numbers, ports, code, scientific/medical prose without PII).
"""
import argparse
import json
import random
import string
from pathlib import Path


def rand_hex(rng, n):
    return "".join(rng.choices("0123456789abcdef", k=n))


def rand_alnum(rng, n):
    return "".join(rng.choices(string.ascii_letters + string.digits, k=n))


def rand_digits(rng, n):
    return "".join(rng.choices(string.digits, k=n))


def make_api_key(rng):
    style = rng.choice(["openai", "github", "aws", "stripe", "hf", "jwt", "slack", "generic"])
    if style == "openai":
        return f"sk-proj-{rand_alnum(rng, 36)}"
    if style == "github":
        return f"ghp_{rand_alnum(rng, 36)}"
    if style == "aws":
        return f"AKIA{''.join(rng.choices(string.ascii_uppercase + string.digits, k=16))}"
    if style == "stripe":
        return f"sk_live_{rand_alnum(rng, 24)}"
    if style == "hf":
        return f"hf_{rand_alnum(rng, 34)}"
    if style == "jwt":
        return f"eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.{rand_alnum(rng, 32)}.{rand_alnum(rng, 24)}"
    if style == "slack":
        return f"xoxb-{rand_digits(rng, 11)}-{rand_digits(rng, 12)}-{rand_alnum(rng, 24)}"
    return f"api_{rand_hex(rng, 32)}"


def make_password(rng):
    words = ["Tr0ub4dor", "S3cur3", "Pr0dDB", "K8sAdm!n", "V@ult99", "Cl0udKey", "N3tPass", "D3pl0y"]
    return f"{rng.choice(words)}!{rand_alnum(rng, 6)}{rng.choice('@#$%&')}"


def make_ipv4(rng):
    return f"{rng.randint(10, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def make_ipv6(rng):
    return ":".join(rand_hex(rng, 4) for _ in range(8))


def make_mac(rng):
    return ":".join(rand_hex(rng, 2).upper() for _ in range(6))


FIRST_NAMES = [
    "Amina", "Kenji", "Sofia", "Lukas", "Priya", "Mateo", "Wei", "Fatima",
    "Jonas", "Yuki", "Nadia", "Carlos", "Elena", "Tariq", "Minji", "Olivier",
    "Ananya", "Marek", "Aisha", "Henrik", "Mei", "Diego", "Zainab", "Klara",
]
LAST_NAMES = [
    "Diallo", "Tanaka", "Morales", "Weber", "Patel", "Silva", "Chen", "Al-Mansoor",
    "Lindqvist", "Sato", "Kowalski", "Hernandez", "Rossi", "Haddad", "Kim", "Laurent",
    "Sharma", "Nowak", "Okafor", "Jensen", "Wang", "Rojas", "Farooq", "Bauer",
]
ORGS = [
    "Northstar Labs", "Helios Cloud Systems", "Kestrel Health", "Meridian Fintech",
    "Solstice Robotics", "Atlas BioMetrics", "Vanguard Logistics", "Cinder Security",
    "Aurelia Networks", "Boreal Analytics", "Cascade Pharma", "Nimbus Payments",
]
DOMAINS = [
    "northstar.io", "helioscloud.dev", "kestrelhealth.org", "meridianpay.com",
    "solstice-ai.net", "atlasbio.co", "borealdata.eu", "nimbusfin.jp",
]


def build_tagged_text(parts):
    """parts is a list of (str, label_or_None). Returns (text, spans)."""
    out = []
    spans = []
    pos = 0
    for chunk, lbl in parts:
        start = pos
        out.append(chunk)
        pos += len(chunk)
        if lbl is not None:
            spans.append({"start": start, "end": pos, "label": lbl})
    return "".join(out), spans


def gen_devsecops_doc(rng):
    fn, ln = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    full = f"{fn} {ln}"
    org = rng.choice(ORGS)
    dom = rng.choice(DOMAINS)
    user = f"{fn.lower()}.{ln.lower()}{rng.randint(1, 99)}"
    email = f"{user}@{dom}"
    key1 = make_api_key(rng)
    key2 = make_api_key(rng)
    pwd = make_password(rng)
    ip = make_ipv4(rng)
    ip6 = make_ipv6(rng)
    mac = make_mac(rng)
    url = f"https://api.{dom}/v2/internal/billing"
    emp_id = f"EMP-{rand_digits(rng, 6)}"
    date_str = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"

    template = rng.randint(0, 4)
    if template == 0:
        parts = [
            ("# Production .env exported by ", None), (full, "PERSON"), (" (", None), (email, "EMAIL"), (")\n", None),
            ("APP_ENV=production\nSERVICE_OWNER=", None), (org, "ORGANIZATION"), ("\n", None),
            ("OPENAI_API_KEY=", None), (key1, "API_KEY"), ("\n", None),
            ("GITHUB_TOKEN=", None), (key2, "API_KEY"), ("\n", None),
            ("DB_HOST=", None), (ip, "IP_ADDRESS"), ("\n", None),
            ("DB_USER=", None), (user, "USERNAME"), ("\n", None),
            ("DB_PASSWORD=", None), (pwd, "PASSWORD"), ("\n", None),
            ("WEBHOOK_URL=", None), (url, "URL"), ("\n", None),
            ("PORT=5432\nMAX_RETRIES=3\nLOG_LEVEL=INFO\n", None),
        ]
    elif template == 1:
        parts = [
            ("[", None), (date_str, "DATE_TIME"), (" 14:22:09 UTC] ERROR auth_proxy: Token validation failed for user ", None),
            (user, "USERNAME"), (" (employee ", None), (emp_id, "ACCOUNT_ID"), (") from client IP ", None),
            (ip, "IP_ADDRESS"), (" (MAC ", None), (mac, "IP_ADDRESS"), (").\n", None),
            ("Authorization: Bearer ", None), (key1, "API_KEY"), ("\n", None),
            ("Upstream endpoint: ", None), (url, "URL"), (" returned HTTP 403 Forbidden (retry_count=2, timeout_ms=1500).\n", None),
            ("Escalated to on-call engineer ", None), (full, "PERSON"), (" at ", None), (email, "EMAIL"), (".", None),
        ]
    elif template == 2:
        parts = [
            ("Incident Report — ", None), (org, "ORGANIZATION"), ("\n", None),
            ("Reported on ", None), (date_str, "DATE_TIME"), (" by ", None), (full, "PERSON"), (".\n", None),
            ("A developer accidentally committed a database connection string: postgres://", None),
            (user, "USERNAME"), (":", None), (pwd, "PASSWORD"), ("@", None), (ip, "IP_ADDRESS"), (":5432/prod_ledger\n", None),
            ("In addition, the CI script exposed ", None), (key1, "API_KEY"), (" while calling ", None), (url, "URL"), (".\n", None),
            ("Please rotate credentials immediately and notify ", None), (email, "EMAIL"), (".", None),
        ]
    elif template == 3:
        parts = [
            ('{"timestamp": "', None), (date_str, "DATE_TIME"), ('", "service": "gateway-v2.4.1", "status": 500, ', None),
            ('"actor": {"name": "', None), (full, "PERSON"), ('", "email": "', None), (email, "EMAIL"),
            ('", "account_id": "', None), (emp_id, "ACCOUNT_ID"), ('"}, ', None),
            ('"network": {"ipv6": "', None), (ip6, "IP_ADDRESS"), ('", "port": 8443}, ', None),
            ('"headers": {"x-api-key": "', None), (key1, "API_KEY"), ('", "cookie": "session_id=', None),
            (rand_hex(rng, 24), "API_KEY"), ('"}}', None),
        ]
    else:
        parts = [
            ("Hi team, can someone check why deployment v3.11.0 is failing on node ", None), (ip, "IP_ADDRESS"), ("?\n", None),
            ("I tested locally with curl -H 'Authorization: Bearer ", None), (key1, "API_KEY"), ("' ", None), (url, "URL"),
            (" using my login ", None), (user, "USERNAME"), (" and temporary password ", None), (pwd, "PASSWORD"), (".\n", None),
            ("Thanks, ", None), (full, "PERSON"), (" (", None), (org, "ORGANIZATION"), (")", None),
        ]
    text, spans = build_tagged_text(parts)
    return {"text": text, "spans": spans, "language": "en", "source": "prog_devsecops"}


HARD_NEG_TEMPLATES = [
    "To configure the reverse proxy, set listen_port = {p1}, keepalive_timeout = {p2}s, and worker_connections = {p3}. Ensure TLS 1.3 is enabled and HTTP/2 multiplexing is active for latency-sensitive endpoints.",
    "In Python 3.12, asyncio.TaskGroup provides structured concurrency. When running pytest v8.{v1}.{v2}, pass -k 'test_parser' to isolate unit tests. Error code HTTP {code} indicates an upstream gateway timeout.",
    "Cardiovascular physiology notes: normal resting heart rate ranges from 60 to 100 beats per minute, while systolic blood pressure below 120 mmHg and diastolic below 80 mmHg is classified as normal. First-line antihypertensive agents include ACE inhibitors, calcium channel blockers, and thiazide diuretics.",
    "The transformer attention mechanism computes Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V. With hidden dimension d_model = {d1}, num_heads = {h1}, and context window {ctx} tokens, rotary positional embeddings (RoPE) preserve relative token distances efficiently.",
    "SELECT category, COUNT(*) AS total_orders, AVG(unit_price) AS mean_price FROM warehouse.sales_ledger WHERE quantity > {q1} AND status = 'COMPLETED' GROUP BY category ORDER BY total_orders DESC LIMIT 25;",
    "Release notes for engine v{v1}.{v2}.{v3}: reduced memory allocation by {pct}% during batch tokenization, fixed an edge case in UTF-8 normalization (U+200B zero-width space), and improved INT8 quantization throughput on x86_64 AVX-512 CPUs.",
    "La fotosíntesis convierte la energía luminosa en energía química almacenada en moléculas de glucosa. El proceso ocurre en los cloroplastos mediante dos fases principales: las reacciones dependientes de la luz y el ciclo de Calvin.",
    "Die Quantenmechanik beschreibt das Verhalten von Teilchen auf atomarer und subatomarer Ebene. Nach der Heisenbergschen Unschärferelation können Ort und Impuls eines Teilchens nicht gleichzeitig beliebig genau bestimmt werden.",
    "Les algorithmes de tri par fusion (merge sort) présentent une complexité temporelle garantie de O(n log n) dans le pire des cas, avec un espace auxiliaire de O(n), ce qui les rend adaptés au tri stable de grandes séquences.",
    "アルゴリズムの計算量解析では、入力サイズ n に対する時間計算量と空間計算量を漸近記法（O記法）で評価します。ハッシュテーブルの平均検索時間は O(1) ですが、衝突が多い最悪ケースでは O(n) となります。",
    "在分布式系统中，共识算法（如 Raft 和 Paxos）用于在节点可能发生故障的网络环境下维持状态机副本的一致性。通常需要至少 2f+1 个节点才能容忍 f 个崩溃故障。",
    "الذكاء الاصطناعي وتعلم الآلة يعتمدان على الشبكات العصبية العميقة لتحليل الأنماط في البيانات الضخمة. تستخدم المحولات آلية الانتباه الذاتي لمعالجة التسلسلات النصية بكفاءة عالية.",
    "O protocolo TCP garante entrega ordenada e confiável de pacotes através de números de sequência, confirmações (ACK) e controle de congestionamento com janela deslizante.",
    "Docker Compose allows defining multi-container applications in YAML. Set restart: unless-stopped, expose internal port {p1}, and mount read-only configuration volumes to harden runtime isolation.",
    "A balanced binary search tree such as a Red-Black Tree or AVL Tree maintains height O(log n), supporting insertion, deletion, and lookup in logarithmic worst-case time.",
]


def gen_hard_neg(rng):
    tmpl = rng.choice(HARD_NEG_TEMPLATES)
    text = tmpl.format(
        p1=rng.choice([8080, 8443, 5432, 6379, 9090, 3000]),
        p2=rng.randint(15, 120),
        p3=rng.choice([512, 1024, 2048, 4096]),
        v1=rng.randint(1, 5),
        v2=rng.randint(0, 19),
        v3=rng.randint(0, 12),
        code=rng.choice([400, 401, 403, 404, 429, 502, 503, 504]),
        d1=rng.choice([384, 512, 768, 1024]),
        h1=rng.choice([6, 8, 12, 16]),
        ctx=rng.choice([512, 2048, 4096, 8192]),
        q1=rng.randint(5, 500),
        pct=rng.randint(12, 48),
    )
    lang = "en"
    if "fotosíntesis" in text: lang = "es"
    elif "Quantenmechanik" in text: lang = "de"
    elif "algorithmes" in text: lang = "fr"
    elif "アルゴリズム" in text: lang = "ja"
    elif "分布式" in text: lang = "zh"
    elif "الذكاء" in text: lang = "ar"
    elif "protocolo TCP" in text: lang = "pt"
    return {"text": text, "spans": [], "language": lang, "source": "prog_hard_neg"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/processed/pii_prog_augment.jsonl")
    parser.add_argument("--n-secrets", type=int, default=3500)
    parser.add_argument("--n-negatives", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for _ in range(args.n_secrets):
        rows.append(gen_devsecops_doc(rng))
    for _ in range(args.n_negatives):
        rows.append(gen_hard_neg(rng))
    rng.shuffle(rows)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} programmatic PII augmentation docs ({args.n_secrets} secrets, {args.n_negatives} hard negatives) -> {out_path}")


if __name__ == "__main__":
    main()
