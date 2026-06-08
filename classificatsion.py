import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Klassifikatsiya uchun kerakli sklearn modullari
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Har bir bo'limni konsolda chiroyli ajratib ko'rsatish funksiyasi
def konsol_sarlavhasi(matn):
    print("\n" + "=" * 85)
    print(matn.upper())
    print("=" * 85)

# -----------------------------------------------------------------------------------------
# ASOSIY FUNKSIYA: SOF KLASSIFIKATSIYA PIPELINE
# -----------------------------------------------------------------------------------------
def toliq_klassifikatsiya_tahlili(fayl_nomi, target_ustun, drop_ustunlar=None, loyiha_nomi="Loyiha", test_fayl_nomi=None):
    konsol_sarlavhasi(fayl_nomi + " - Ma'lumotlarni Yuklash va Dastlabki Tahlil")
    
    # 1. Datasetni yuklab olamiz
    df = pd.read_csv(fayl_nomi)
    print(f"Datasetning boshlang'ich o'lchami: {df.shape}")
    
    # Dublikatlarni tozalaymiz
    df = df.drop_duplicates()
    
    # Modelga umuman ta'sir qilmaydigan (ID, Ismlar, Text) ustunlarni o'chiramiz
    if drop_ustunlar is not None:
        df = df.drop(columns=drop_ustunlar, errors="ignore")
        
    # 2. Bo'sh (Null/NaN) qiymatlarni to'ldirish
    sonli_ustunlar = df.select_dtypes(include=["int64", "float64"]).columns
    matnli_ustunlar = df.select_dtypes(include=["object"]).columns
    
    # Bo'shliqlarni sonlilar uchun mediana, matnlilar uchun moda bilan to'ldiramiz
    for col in sonli_ustunlar:
        df[col] = df[col].fillna(df[col].median())
    for col in matnli_ustunlar:
        df[col] = df[col].fillna(df[col].mode()[0])
        
    print(f"Klasslar taqsimoti ({target_ustun}):\n{df[target_ustun].value_counts()}")
    
    # 3. Korrelyatsiya xaritasi (Heatmap)
    plt.figure(figsize=(9, 5))
    sns.heatmap(df.select_dtypes(include=["int64", "float64"]).corr(), annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title(f"{loyiha_nomi} - Korrelyatsiya Heatmap", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.show()
    
    # 4. Matnli xususiyatlarni One-Hot Encoding orqali sonlarga o'tkazamiz
    # Target ustunini alohida saqlab turamiz
    y_train_data = df[target_ustun]
    X_train_data = df.drop(columns=[target_ustun])
    
    # Matnli xususiyatlarni (masalan: jinsi, maqsadi, davlati) 0 va 1 ga o'giramiz
    X_train_data = pd.get_dummies(X_train_data, drop_first=True)
    
    # 5. Train / Test qismlarga ajratish
    # Agar ustoz alohida test fayl bergan bo'lsa (Titanic kabi), o'shani yuklaymiz
    if test_fayl_nomi is not None:
        print("\n[INFO] Alohida test fayli aniqlandi, test ma'lumotlari yuklanmoqda...")
        test_df = pd.read_csv(test_fayl_nomi)
        
        if drop_ustunlar is not None:
            test_df = test_df.drop(columns=drop_ustunlar, errors="ignore")
            
        for col in test_df.select_dtypes(include=["int64", "float64"]).columns:
            test_df[col] = test_df[col].fillna(test_df[col].median())
        for col in test_df.select_dtypes(include=["object"]).columns:
            test_df[col] = test_df[col].fillna(test_df[col].mode()[0])
            
        # Titanic test faylida 'Survived' ustuni yo'q, shuning uchun train/testni oddiyroq split qilgan ma'qul,
        # lekin ustoz alohida bergani uchun moslashtirib, ustunlarni bir xil qilamiz:
        X_test_data = pd.get_dummies(test_df, drop_first=True)
        X_train_data, X_test_data = X_train_data.align(X_test_data, join='left', axis=1, fill_value=0)
        
        # Titanic test faylida haqiqiy targetlar bo'lmagani uchun baholashni train_test_split bilan qilamiz:
        X_train, X_test, y_train, y_test = train_test_split(X_train_data, y_train_data, test_size=0.2, random_state=42)
    else:
        # Standart holatda 80% train, 20% testga bo'lamiz
        X_train, X_test, y_train, y_test = train_test_split(X_train_data, y_train_data, test_size=0.2, random_state=42)
        
    # 6. Feature Scaling (Masshtablash)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    loyhadagi_natijalar = []
    
    # 7. Modellarni o'qitish (Logistic Regression va Random Forest)
    modellari = {
        "Logistic Regression (Logistik)": LogisticRegression(max_iter=1000),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    print("\n--> Modellarning sinov ko'rsatkichlari:")
    for nom, model in modellari.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # Aniqlik darajasini hisoblaymiz
        acc = accuracy_score(y_test, y_pred)
        print(f"   * {nom:32} -> Accuracy: {acc:.4f}")
        
        # Precision, Recall va F1-Score hisoboti
        print(f"\nDetailed Classification Report for {nom}:\n")
        print(classification_report(y_test, y_pred))
        
        loyhadagi_natijalar.append({"Model": nom, "Accuracy": acc})
        
    # 8. Confusion Matrix (Adashish Matritsasi) - Logistic Regression misolida
    log_pred = modellari["Logistic Regression (Logistik)"].predict(X_test_scaled)
    cm = confusion_matrix(y_test, log_pred)
    
    plt.figure(figsize=(5.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples")
    plt.title(f"{loyiha_nomi} - Confusion Matrix", fontsize=11, fontweight="bold")
    plt.ylabel("Haqiqiy holat (Actual)")
    plt.xlabel("Bashorat qilingan holat (Predicted)")
    plt.tight_layout()
    plt.show()

    return pd.DataFrame(loyhadagi_natijalar)

# =========================================================================================
# LOYIHALARNI KETMA-KET ISHGA TUSHIRISH (KLASSIFIKATSIYA)
# =========================================================================================

# 1. Social Network Ads Tahlili
social_summary = toliq_klassifikatsiya_tahlili(
    fayl_nomi="Social_Network_Ads.csv",
    target_ustun="Purchased",
    drop_ustunlar=None,
    loyiha_nomi="Social Network Ads"
)

# 2. Advertising (Reklama bosingani) Tahlili
# Ad Topic Line, City, Country va Timestamp modelga to'g'ridan-to'g'ri berilmaydi, o'chiramiz
adv_summary = toliq_klassifikatsiya_tahlili(
    fayl_nomi="advertising.csv",
    target_ustun="Clicked on Ad",
    drop_ustunlar=["Ad Topic Line", "City", "Country", "Timestamp"],
    loyiha_nomi="Advertising Click"
)

# 3. Loan Data (Kredit qaytishi) Tahlili
loan_summary = toliq_klassifikatsiya_tahlili(
    fayl_nomi="loan_data.csv",
    target_ustun="not.fully.paid",
    drop_ustunlar=None,
    loyiha_nomi="Loan Repayment"
)

# 4. Titanic Omon Qolish Tahlili
# PassengerId, Name, Ticket, Cabin kabi unikal matnlarni tashlab yuboramiz
titanic_summary = toliq_klassifikatsiya_tahlili(
    fayl_nomi="titanic_train.csv",
    target_ustun="Survived",
    drop_ustunlar=["PassengerId", "Name", "Ticket", "Cabin"],
    loyiha_nomi="Titanic Survival",
    test_fayl_nomi="titanic_test.csv"
)

# =========================================================================================
# YAKUNIY NATIJALAR JAMLANMASI (USTOZGA TAYYOR JADVALLAR)
# =========================================================================================
konsol_sarlavhasi("Klassifikatsiya Topshiriqlari Yakuniy Jamlanma Jadvallari")

print("\n[1] SOCIAL NETWORK ADS NATIJALARI:")
print(social_summary.to_string(index=False))

print("\n[2] ADVERTISING CLICK NATIJALARI:")
print(adv_summary.to_string(index=False))

print("\n[3] LOAN DATA (KREDIT) NATIJALARI:")
print(loan_summary.to_string(index=False))

print("\n[4] TITANIC SURVIVAL NATIJALARI:")
print(titanic_summary.to_string(index=False))