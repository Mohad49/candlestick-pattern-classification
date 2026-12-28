# تشغيل المشروع على حاسوب جديد (Windows)

المطلوب: Python 3.11 (مع خيار Add to PATH) واتصال إنترنت لتثبيت المكتبات.

فك الضغط، ثم افتح PowerShell داخل مجلد goruntu ونفّذ بالترتيب:

```powershell
py -3.11 -m venv .venv
```
```powershell
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
```
```powershell
.\.venv\Scripts\python build_dataset.py
```
```powershell
.\.venv\Scripts\python experiments.py
```

- `build_dataset.py` يعيد رسم الصور من ملفات `data/` المحفوظة.
- `experiments.py` قد يأخذ أكثر من 10 دقائق، ويكتب النتائج في `results/`. أفضل نتيجة متوقعة: HOG + Random Forest بـ macro-F1 = 0.68.
- **لا تشغّل `download_data.py`** إذا أردت نفس الأرقام: يستبدل البيانات بأحدث منها.
- لا توجد واجهة رسومية؛ المشروع سكربتات تعمل من الطرفية.
