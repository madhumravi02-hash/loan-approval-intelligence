"""Offline integration checks. These tests never load dotenv or call OpenAI."""
from pathlib import Path
import requests
import pytest
from src.data import make_demo
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from api.main import app

client=TestClient(app)

def test_api_health_and_prediction():
    health=client.get("/health")
    assert health.status_code==200
    assert health.json()["model_loaded"] is True
    prediction=client.post("/predict",json={
      "Married":"Yes","Dependents":"0","Education":"Graduate","Self_Employed":"No",
      "ApplicantIncome":5000,"CoapplicantIncome":0,"LoanAmount":120,"Loan_Amount_Term":360,
      "Credit_History":1,"Property_Area":"Urban"})
    assert prediction.status_code==200
    body=prediction.json()
    assert body["prediction"] in {"Y","N"}
    assert 0<=body["approval_probability"]<=1
    assert body["top_global_features"]

def test_streamlit_uses_api_and_has_no_openai_call(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED","1")
    monkeypatch.setenv("OPENAI_API_KEY","")
    monkeypatch.setenv("ENABLE_OPENAI_EXPLANATIONS","false")
    def local_api_post(url, json, timeout):
        response=client.post("/predict",json=json)
        class Response:
            def raise_for_status(self):
                if response.status_code>=400: raise requests.HTTPError(response.text)
            def json(self): return response.json()
        return Response()
    monkeypatch.setattr(requests,"post",local_api_post)
    entry=Path(__file__).resolve().parents[1]/"app/streamlit_app.py"
    at=AppTest.from_file(str(entry)).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any("likely" in str(item.value).lower() for item in at.subheader)

def test_configuration_paths_and_notebook_count():
    root=Path(__file__).resolve().parents[1]
    assert (root/"app/streamlit_app.py").exists()
    assert (root/"scripts/start-api.sh").exists()
    assert (root/"scripts/start-ui.sh").exists()
    assert len(list((root/"notebooks").glob("*.ipynb")))==7
    compose=(root/"docker-compose.yml").read_text(encoding="utf-8")
    render=(root/"render.yaml").read_text(encoding="utf-8")
    dockerfile=(root/"Dockerfile").read_text(encoding="utf-8")
    dockerignore=(root/".dockerignore").read_text(encoding="utf-8")
    gitignore=(root/".gitignore").read_text(encoding="utf-8")
    requirements=(root/"requirements.txt").read_text(encoding="utf-8")
    assert "app/streamlit_app.py" in compose
    assert "./scripts/start-api.sh" in render
    assert "./scripts/start-ui.sh" in render
    assert "COPY requirements.txt ." in dockerfile and "COPY . ." in dockerfile
    assert "data/raw/**" in dockerignore and "models/**" in dockerignore and ".env" in dockerignore
    assert "data/raw/**" in gitignore and "models/*" in gitignore and ".env" in gitignore
    assert "tensorflow" in requirements
    assert "OPENAI_API_KEY" not in compose
    assert "ALLOW_SYNTHETIC_DEMO" in render

def test_demo_generator_never_overwrites_existing_dataset(tmp_path):
    target=tmp_path/"loan_applications.csv"
    target.write_text("existing data",encoding="utf-8")
    with pytest.raises(FileExistsError): make_demo(path=target)
