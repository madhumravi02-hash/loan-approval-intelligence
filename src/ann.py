"""Optional Keras ANN experiment; requires TensorFlow."""
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from src.data import ROOT,FEATURES,NUMERIC,CATEGORICAL,PROCESSED
def main():
    try: import tensorflow as tf
    except ImportError as e: raise SystemExit("Optional dependency: pip install tensorflow") from e
    df=pd.read_csv(PROCESSED); X=df[FEATURES]; y=df.Loan_Status.map({"N":0,"Y":1}); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    prep=ColumnTransformer([("num",SimpleImputer(strategy="median",add_indicator=True),NUMERIC),("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CATEGORICAL)])
    a=prep.fit_transform(Xtr); b=prep.transform(Xte); scaler=StandardScaler(); a=scaler.fit_transform(a); b=scaler.transform(b)
    model=tf.keras.Sequential([tf.keras.layers.Input((a.shape[1],)),tf.keras.layers.Dense(32,activation="relu"),tf.keras.layers.Dropout(.25),tf.keras.layers.Dense(16,activation="relu"),tf.keras.layers.Dense(1,activation="sigmoid")])
    model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy",tf.keras.metrics.AUC(name="auc")]); model.fit(a,ytr,validation_split=.2,epochs=100,batch_size=32,callbacks=[tf.keras.callbacks.EarlyStopping(patience=8,restore_best_weights=True)],verbose=0)
    out=ROOT/"models";out.mkdir(exist_ok=True);model.save(out/"neural_network.keras")
    joblib.dump({"preprocessor":prep,"scaler":scaler},out/"ann_transformers.joblib")
    metrics=model.evaluate(b,yte,verbose=0,return_dict=True)
    (out/"ann_metrics.json").write_text(json.dumps({"test_metrics":{k:float(v) for k,v in metrics.items()}},indent=2)); print("ANN and its fitted input transformers saved. Compare cautiously with classical baselines.")
if __name__=="__main__":main()
