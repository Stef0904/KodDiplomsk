Hotel ML projekat (Linear Regression, Random Forest, SVR)

Ovaj projekat predstavlja praktičnu implementaciju diplomskog rada:
„Komparativna analiza metoda mašinskog učenja u predviđanju turističke potražnje“.

Modeli mašinskog učenja se koriste za prognozu broja noćenja, dok se ukupan prihod računa kao izvedena vrijednost na osnovu prognoziranih noćenja i unijete prosječne cijene noćenja (ADR).

1) Struktura projekta

data/raw/ – originalni Excel fajl

src/ – kod (učitavanje, feature inženjering, treniranje, evaluacija, predikcija)

models/ – snimljen najbolji model + metadata

reports/figures/ – grafikoni (za diplomski rad)

reports/code_screenshots/ – slike koda

reports/metrics_*.csv – poređenje metrika po modelima

2) Pokretanje u VS Code (korak-po-korak)

Pretpostavka: instaliran Python 3.10+

Otvori folder hotel_ml_project u VS Code.

Otvori terminal (View → Terminal).

Kreiraj virtualno okruženje:

Windows:

python -m venv .venv
.venv\Scripts\activate


macOS/Linux:

python3 -m venv .venv
source .venv/bin/activate


Instaliraj biblioteke:

pip install -r requirements.txt

3) Trening + evaluacija + izbor najboljeg modela

Prognoza broja noćenja:

python -m src.train --target "Broj nocenja"


Nakon izvršavanja:

reports/figures/ → grafikoni (actual vs predicted + residuals)

reports/metrics_Broj nocenja.csv → MAE, RMSE, MAPE, R²

models/best_model_Broj nocenja.joblib → snimljen najbolji model

models/best_model_Broj nocenja_metadata.json → parametri i metrika

Model koristi:

vremensku varijablu (trend)

cikličnu sezonalnost (sin/cos transformacije mjeseca)

Fourier komponente

Nema lag varijabli.

4) Predikcija (menadžerski workflow)

U Excel (data/raw/DAtasetHotel.xlsx) dodaj novi mjesec.

Ostavi kolonu Broj nocenja praznu.

Pokreni:

python -m src.predict --target "Broj nocenja"


Program će tražiti unos:

Unesite prosječnu cijenu noćenja (ADR):


Sistem zatim:

prognozira broj noćenja

računa prihod:
Prihod = Prognozirana noćenja × Uneseni ADR

Rezultat se ispisuje u terminal i snima u:

reports/prediction_Broj nocenja.txt

reports/prediction_Broj nocenja.csv

5) Prihod – način izračuna

U ovom projektu model ne predviđa direktno prihod.

Prihod se računa kao:

Ukupan prihod = Broj noćenja × ADR


Na taj način menadžment može simulirati različite cjenovne scenarije promjenom ADR-a.

6) Napomena o datasetu

Kod čita sheet:

finalni_mjesecni_podaci


iz fajla:

data/raw/DAtasetHotel.xlsx
