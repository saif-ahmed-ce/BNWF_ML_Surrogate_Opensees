# BNWF_ML_Surrogate_Opensees
This OpenSeesPy script is used for BNWF model running. This will conduct the ML analysis and generate graphs.

1. Go to your project folder

cd /d "Project Directory"

2. Create a virtual environment using py -3.12

py -3.12 -m venv .venv312

Activate it

.venv312\Scripts\activate

3. Upgrade pip and install dependencies (except openseespy)

python -m pip install --upgrade pip
pip install numpy pandas scipy scikit-learn xgboost shap salib joblib seaborn matplotlib


4. Install Visual C++ Redistributable (required for openseespy)

Download the VC_redist.x64.exe from Microsoft and install it silently:
curl -o "%TEMP%\vc_redist.x64.exe" "https://aka.ms/vs/17/release/vc_redist.x64.exe"
"%TEMP%\vc_redist.x64.exe" /install /quiet /norestart


5. Now install OpenSeesPy

pip install openseespy


6. Test import (should not throw an error)

python -c "import openseespy.opensees as ops; print('OpenSeesPy OK')"


7. Run your script

python "Opensees Pile Analysis.py"
