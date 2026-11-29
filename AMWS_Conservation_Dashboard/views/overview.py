import streamlit as st
def render(ctx):
 df=ctx["df"]; st.subheader("Survey Overview")
 a,b,c,d=st.columns(4); a.metric("Survey records",len(df)); b.metric("Columns",df.shape[1]); c.metric("Duplicate rows",int(df.duplicated().sum())); d.metric("Missing cells",int(df.isna().sum().sum()))
 st.markdown("### Objective-aligned indicators"); st.info("Overview summarizes uploaded survey data. Clustering and prediction outputs are computed in their respective sections.")
 if ctx["q31"]: st.metric("Participation target responses available",int(df["_Participation Target"].notna().sum()))
 st.dataframe(df.head(10),use_container_width=True); st.download_button("Download uploaded data as CSV",df.to_csv(index=False).encode(),"amws_uploaded_data.csv","text/csv")
