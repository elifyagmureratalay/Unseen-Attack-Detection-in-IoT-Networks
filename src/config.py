from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

RANDOM_SEED = 42

ATTACK_FAMILIES = {
    "Benign": [
        "Benign_Final",
    ],
    "DDoS": [
        "DDoS-ACK_Fragmentation",
        "DDoS-HTTP_Flood",
        "DDoS-ICMP_Flood",
        "DDoS-ICMP_Fragmentation",
        "DDoS-PSHACK_FLOOD",
        "DDoS-RSTFINFLOOD",
        "DDoS-SYN_Flood",
        "DDoS-SlowLoris",
        "DDoS-SynonymousIP_Flood",
        "DDoS-TCP_Flood",
        "DDoS-UDP_Flood",
        "DDoS-UDP_Fragmentation",
    ],
    "DoS": [
        "DoS-HTTP_Flood",
        "DoS-SYN_Flood",
        "DoS-TCP_Flood",
        "DoS-UDP_Flood",
    ],
    "Recon": [
        "Recon-HostDiscovery",
        "Recon-OSScan",
        "Recon-PingSweep",
        "Recon-PortScan",
        "VulnerabilityScan",
    ],
    "Web": [
        "Backdoor_Malware",
        "BrowserHijacking",
        "CommandInjection",
        "SqlInjection",
        "Uploading_Attack",
        "XSS",
    ],
    "Spoofing": [
        "DNS_Spoofing",
        "MITM-ArpSpoofing",
    ],
    "Mirai": [
        "Mirai-greeth_flood",
        "Mirai-greip_flood",
        "Mirai-udpplain",
    ],
    "BruteForce": [
        "DictionaryBruteForce",
    ],
}

ATTACK_TYPE_TO_FAMILY = {
    attack_type: family
    for family, attack_types in ATTACK_FAMILIES.items()
    for attack_type in attack_types
}

METADATA_COLUMNS = [
    "attack_type",
    "attack_family",
    "label",
    "source_file",
]

SAMPLE_TARGETS = {
    "Benign": 100_000,
    "DDoS": 50_000,
    "DoS": 50_000,
    "Mirai": 50_000,
    "Recon": 50_000,
    "Spoofing": 50_000,
    "Web": 24_829,
    "BruteForce": 13_064,
}

SPLIT_RATIOS = {
    "train": 0.6,
    "validation": 0.2,
    "test": 0.2,
}

METADATA_COLUMNS = [
    "attack_type",
    "attack_family",
    "label",
    "source_file",
    "source_row",
]