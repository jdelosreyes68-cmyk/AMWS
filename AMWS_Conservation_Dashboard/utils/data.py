from pathlib import Path
import pandas as pd

def read_upload(upload):
    if upload.name.lower().endswith(".csv"): return pd.read_csv(upload)
    return pd.read_excel(upload)

def clean_headers(df):
    df=df.copy(); df.columns=[str(c).replace("\n"," ").strip() for c in df.columns]; return df

def clean_survey_data(raw):
    """Conservative, transparent cleaning: normalize headers/text/blanks, remove fully empty rows and exact duplicates, filter explicit consent when detected."""
    df=clean_headers(raw.copy())
    # Normalize whitespace and blank strings without altering meaningful response values.
    for c in df.select_dtypes(include=["object"]).columns:
        df[c]=df[c].map(lambda x: x.strip() if isinstance(x,str) else x)
        df[c]=df[c].replace(r"^\s*$", pd.NA, regex=True)
    empty_rows=int(df.isna().all(axis=1).sum()); df=df.dropna(how="all")
    duplicates=int(df.duplicated().sum()); df=df.drop_duplicates().copy()
    consent_col=next((c for c in df.columns if "consent" in c.lower()),None)
    consent_removed=0
    if consent_col:
        yes=df[consent_col].astype(str).str.strip().str.lower().isin(["yes","true","1","consented","i agree"])
        consent_removed=int((~yes).sum()); df=df.loc[yes].copy()
    report={"empty_rows_removed":empty_rows,"duplicate_rows_removed":duplicates,"consent_rows_removed":consent_removed,"consent_column":consent_col,"rows_before":len(raw),"rows_after":len(df),"missing_cells_retained":int(df.isna().sum().sum())}
    return df,report

def find_question_cols(df):
    return {n: next((c for c in df.columns if str(c).startswith(f"{n}.") or f"[{n}." in str(c) or f"[{n} " in str(c)),None) for n in range(1,37)}

def build_context(df):
    from .scoring import likert_num, target_class
    q=find_question_cols(df)
    q6_10=[c for c in df.columns if any(f"[{n}." in c for n in range(6,11))]
    q11_15=[c for c in df.columns if any(f"[{n}." in c for n in range(11,16))]
    q16_18=[c for c in df.columns if any(f"[{n}." in c for n in range(16,19))]
    q19_25=[c for c in df.columns if any(f"[{n}." in c for n in range(19,26))]
    q26_30=[c for c in df.columns if any(f"[{n}." in c for n in range(26,31))]
    q31=next((c for c in df.columns if "31." in c and ("particip" in c.lower() or "likelihood" in c.lower())),None)
    items=q6_10+q11_15+q16_18+q19_25+q26_30; numeric=pd.DataFrame(index=df.index)
    for c in items: numeric[c]=likert_num(df[c])
    for c in q16_18:
        if c in numeric: numeric[c]=6-numeric[c]
    demographics=[c for c in df.columns if any(t in c.lower() for t in ["age","edad","gender","sekso","education","edukasyon","occupation","trabaho","distansya","distance"])]
    df=df.copy(); df["_Participation Target"]=df[q31].map(target_class) if q31 else float("nan")
    return {"df":df,"numeric":numeric,"demographics":demographics,"q6_10":q6_10,"q11_15":q11_15,"q16_18":q16_18,"q19_25":q19_25,"q26_30":q26_30,"q31":q31,"likert_cols":items}
