LIKERT = {"Strongly Disagree":1,"Disagree":2,"Neutral":3,"Agree":4,"Strongly Agree":5,"Never":1,"Rarely":2,"Sometimes":3,"Often":4,"Always":5,"Very Likely":5,"Likely":4,"Neutral / Unsure":3,"Unlikely":2,"Very Unlikely":1}
def normalize_answer(v):
    import pandas as pd
    if pd.isna(v): return v
    return str(v).strip()
def likert_num(s): return s.map(LIKERT)
def target_class(v):
    import pandas as pd
    if pd.isna(v): return float("nan")
    s=str(v).lower().strip()
    if "very likely" in s or s=="likely" or ("likely" in s and "unlikely" not in s): return "Likely to participate"
    if "unlikely" in s or "not likely" in s or "neutral" in s or "unsure" in s: return "Unlikely / uncertain"
    return float("nan")
