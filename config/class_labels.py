FOLDER_TO_LABEL = {
    "Good": "Good",
    "Reject_Epoxy touch wall": "Reject_Epoxy",
    "Reject_Marginal_Epoxy touch wall": "Reject_Marginal",
    "Reject_Seal void": "Reject_SealVoid",
    # Auto Run sorted folder names
    "Reject_Epoxy": "Reject_Epoxy",
    "Reject_Marginal": "Reject_Marginal",
    "Reject_SealVoid": "Reject_SealVoid",
}

# 3-class: merge Marginal into its own class
LABEL_TO_ID_3CLASS = {
    "Good": 0,
    "Reject_Epoxy": 1,
    "Reject_SealVoid": 2,
}

# 4-class: separate Marginal
LABEL_TO_ID_4CLASS = {
    "Good": 0,
    "Reject_Epoxy": 1,
    "Reject_Marginal": 2,
    "Reject_SealVoid": 3,
}

ID_TO_LABEL_3CLASS = {v: k for k, v in LABEL_TO_ID_3CLASS.items()}
ID_TO_LABEL_4CLASS = {v: k for k, v in LABEL_TO_ID_4CLASS.items()}

# For display
LABEL_DISPLAY = {
    "Good": "Good",
    "Reject_Epoxy": "Reject - Epoxy Touch Wall",
    "Reject_Marginal": "Reject - Marginal Epoxy",
    "Reject_SealVoid": "Reject - Seal Void",
}

LABEL_COLORS = {
    "Good": (0, 200, 0),
    "Reject_Epoxy": (0, 0, 255),
    "Reject_Marginal": (0, 165, 255),
    "Reject_SealVoid": (255, 0, 0),
}
