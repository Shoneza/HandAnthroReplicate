# HandAnthroReplicate

This is replication of HandAnthro project developed by F.Zhou, et al. for the A4 paper size instead of US letter due to its rarity outside of the United States.

## Using the program

This program processes a photo of a hand on paper and saves a rectified hand image along with metadata about the processing.

### Before you start

- Install Python 3.11.
- Using python environment is recomended, see https://www.w3schools.com/python/python_virtualenv.asp
- Make sure the model files are present in the `models` folder: `sam_hq_vit_l.pth` and `hand_landmarker.task`.sam_hq_vit_l.pth can be find here https://huggingface.co/lkeab/hq-sam/tree/main
- python torch is requried for this project. Following instructions here to install it properly. See https://pytorch.org/get-started/locally/

Open a terminal in the project folder and install the packages listed in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

If you prefer to keep the project packages separate from other Python projects, create and activate a virtual environment first:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the regular installation command above or follow your organization's Python environment policy.

### Run it on an image

1. Download the project as a ZIP from GitHub and extract it, or use a copy of the project you already have.
2. Open the extracted project folder. In Windows File Explorer, you can open a terminal in the folder by right-clicking it and choosing **Open in Terminal**.
3. Put your input image in the project folder, or note its full file path.
4. In the terminal, run:

   ```powershell
   python main.py "images\hand1.jpg"
   ```

   `images\hand1.jpg` is the example image included with the project. Replace it with the path to your own image. Keep the quotes if the path contains spaces.

By default, results are saved in `outputs\<image-name>\`, where `<image-name>` is the input filename without its extension. The main result is `hand_processed.png`; `metadata.json` contains processing details. Debug images showing intermediate processing steps are also saved by default.

### Optional settings

Choose a different output folder:

```powershell
python main.py "C:\Users\YourName\Pictures\hand.jpg" --output "C:\Users\YourName\Pictures\hand-results"
```

Save only the final image and metadata, without the intermediate debug images:

```powershell
python main.py "images\hand1.jpg" --no-debug
```

To see all command options, run:

```powershell
python main.py --help
```
