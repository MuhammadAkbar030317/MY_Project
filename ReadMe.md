# 🚗 SML Project — Avtomobilning Yoqilg‘i va Boshqaruv Turini Bashoratlash

Ushbu loyiha avtomobilning texnik xususiyatlari asosida uning **yoqilg‘i turi (Fuel Type)** va **boshqaruv turi (Transmission Type)** ni oldindan aniqlab beradigan Machine Learning modelini yaratadi. Model bir vaqtning o‘zida ikkita targetni bashoratlaydigan **multi-output, multi-class** klassifikator sifatida ishlab chiqilgan.

## 🔍 Foydalanilgan input (features)

Model quyidagi 7 ta asosiy ko‘rsatkichga tayanadi:

- Brand  
- Model  
- Year  
- Mileage  
- Age  
- Mileage_per_year  
- Condition  

## 🧰 Texnologiyalar

- Python (Pandas, NumPy)
- Scikit-learn (MultiOutputClassifier)
- Joblib (modelni saqlash)
- Jupyter Notebook

## 📦 Loyihaning tuzilishi

```
Project/
 ├── Notebooks/      # Tahlil uchun
 ├── Scripts/        # Training va testing va boshqalarni call() qilish uchun
 ├── Source/         # Classlar saqlash uchun
 ├── Model/          # Best model saqlash uchun
 ├── Data/           # Datalarni saqlash uchun
 └── requirements.txt # kutubxona versiyalari uchun
```
## 🎯 Maqsad

Avtomobilning mavjud texnik ko‘rsatkichlari asosida:

- Yoqilg‘i turini aniqlash  
- Boshqaruv turini aniqlash  

