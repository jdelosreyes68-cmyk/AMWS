import streamlit as st
def render(ctx):
 n=ctx["numeric"]; st.subheader("Conservation Knowledge, Attitudes & Behavior")
 for group,title in [(ctx["q6_10"],"Knowledge and awareness (Q6–10)"),(ctx["q11_15"],"Positive conservation attitudes (Q11–15)"),(ctx["q16_18"],"Negative attitude statements (Q16–18, reverse scored)"),(ctx["q19_25"],"Ecological behaviors (Q19–25)"),(ctx["q26_30"],"Willingness to engage (Q26–30")]:
  st.markdown("#### "+title)
  if group:
   scores=n[group].mean().sort_values(ascending=False); st.bar_chart(scores,color="#2F7654"); st.dataframe(scores.rename("Mean score").to_frame().join(n[group].count().rename("Valid responses")),use_container_width=True)
  else: st.caption("Question group not detected.")
