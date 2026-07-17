import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
import joblib 
df=pd.read_csv("insurance.csv")
#print(df.duplicated().sum())
df=df.drop_duplicates()
#print(df.duplicated().sum())
#plt.hist(df['charges'],bins=30)
#plt.xlabel('Charges')
#plt.ylabel('Count')
#plt.title('Distribution of Charges')
#plt.savefig("histogram_charges.png")
#plt.figure(figsize=(10,6))
#sns.boxplot(x='smoker',y='charges',data=df)
#plt.title("Boxplot of Charges ")
#plt.savefig("boxplot_charges.png")
#plt.figure(figsize=(8,6))
#sns.heatmap(df.corr(numeric_only=True),annot=True,cmap="coolwarm")
#plt.title("Correlation Heatmap")
#plt.savefig("Correlation_heatmap.png")
#plt.show()
df=pd.get_dummies(df,drop_first=True)
X=df.drop('charges',axis=1)
Y=df['charges']
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
from sklearn.linear_model import LinearRegression,Ridge,Lasso
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
#Evaluation
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.linear_model import RidgeCV 
from sklearn.linear_model import LassoCV
from sklearn.linear_model import ElasticNetCV
from sklearn.linear_model import ElasticNet
elastic_cv=ElasticNetCV(
    alphas=[0.01,0.1,1,10,100],
    l1_ratio=[0.2,0.5,0.8],
    cv=5,
    random_state=42
)
elastic_cv.fit(x_train,y_train)
#print(f"Best Alpha:{elastic_cv.alpha_}")
#print(f"Best l1_ratio:{elastic_cv.l1_ratio_}")
#lasso_cv=LassoCV(alphas=[0.01,0.1,1,10,100],cv=5,random_state=42)
#lasso_cv.fit(x_train,y_train)
#print(f"best alpha for Lasso:{lasso_cv.alpha_}")
#ridge_cv=RidgeCV(alphas=alphas,cv=5)
#ridge_cv.fit(x_train,y_train)
#print(f"Best Alpha:{ridge_cv.alpha_}")
#best_alpha=1.0
ridge=Ridge(alpha=1.0)
ridge.fit(x_train,y_train)
#y_pred=ridge.predict(x_test)
lasso=Lasso(alpha=10)
lasso.fit(x_train,y_train)
elastic=ElasticNet(alpha=0.01,l1_ratio=0.8)
elastic.fit(x_train,y_train)
#y_pred=elastic.predict(x_test)

#y_pred=lasso.predict(x_test)

mse=mean_squared_error(y_test,y_pred)
R2=r2_score(y_test,y_pred)
print(f"Mean Squared error:{mse}")
print(f"R2 Score:{R2}")
joblib.dump(model,"insurance_model.pkl")
joblib.dump(X.columns.tolist(),"columns.pkl")



