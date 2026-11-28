import os
import requests
import streamlit as st
from dotenv import load_dotenv
load_dotenv()
st.set_page_config(page_title="Loan Approval Intelligence",page_icon="📊")
st.title("Loan Approval Intelligence")
st.caption("Educational model demonstration · Not a lending decision")
with st.form("application"):
    c1,c2=st.columns(2)
    married=c1.selectbox("Married",["No","Yes"]); education=c2.selectbox("Education",["Graduate","Not Graduate"])
    deps=c1.selectbox("Dependents",["0","1","2","3+"])
    employed=c1.selectbox("Self employed",["No","Yes"]); area=c2.selectbox("Property area",["Urban","Semiurban","Rural"])
    income=c1.number_input("Applicant income",min_value=0,value=5000,step=500); co=c2.number_input("Coapplicant income",min_value=0,value=0,step=500)
    loan=c1.number_input("Loan amount (dataset units)",min_value=0.0,value=120.0,step=10.0); term=c2.number_input("Loan term (months)",min_value=1,value=360)
    credit=st.selectbox("Credit history indicator",[1.0,0.0]); submit=st.form_submit_button("Get model estimate")
if submit:
    payload={"Married":married,"Dependents":deps,"Education":education,"Self_Employed":employed,"ApplicantIncome":income,"CoapplicantIncome":co,"LoanAmount":loan,"Loan_Amount_Term":term,"Credit_History":credit,"Property_Area":area}
    try:
        base=os.getenv("API_URL")
        if not base:
            host=os.getenv("API_HOST")
            port=os.getenv("API_PORT")
            base=f"http://{host}:{port}" if host and port else "http://localhost:8000"
        r=requests.post(base+"/predict",json=payload,timeout=15); r.raise_for_status(); result=r.json()
        st.subheader("Model estimate: "+result["label"]); st.metric("Estimated approval probability",f"{result['approval_probability']:.1%}"); st.warning(result["notice"])
        st.markdown("#### Explanation")
        if os.getenv("ENABLE_OPENAI_EXPLANATIONS", "false").lower() == "true" and os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                # Send only the verified prediction and global model-level feature ranking.
                # Never transmit applicant fields or identifying/financial input values.
                prompt="Explain this educational model output in 2-3 simple sentences. Treat feature rankings as global associations, not case-specific reasons or causes. Do not alter the numeric result, claim fairness, or advise a lending decision. State that estimates can be wrong and require human review. Verified model output: "+str({"label":result["label"],"approval_probability":result["approval_probability"],"top_global_features":result.get("top_global_features",[])})
                answer=OpenAI().responses.create(model=os.getenv("OPENAI_MODEL","gpt-4.1-mini"),input=prompt); st.write(answer.output_text)
            except Exception as e: st.info(f"Optional explanation unavailable ({type(e).__name__}). Verified prediction remains above.")
        else: st.write("The classifier estimates from patterns in its training data. This does not establish why a real lender would make a decision. Optional GenAI explanations are disabled unless explicitly enabled in configuration.")
    except requests.RequestException as e: st.error(f"API unavailable. Start FastAPI and train a model first. ({e})")
st.divider(); st.caption("Do not enter identifying information. Demo data is synthetic and unrepresentative.")
