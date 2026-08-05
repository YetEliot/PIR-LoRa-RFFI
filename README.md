This repository provides the official implementation of the **Physics-Informed Residual (PIR)** framework for channel-robust LoRa Radio Frequency Fingerprinting Identification (RFFI). The system is evaluated utilizing a comprehensive public dataset containing signals from LoRa devices. Detailed instructions for configuring the different channel robustness and open-set sub-datasets can be found in the **Dataset Download & Setup** section. The **Usage** section covers the execution of the full training and zero-shot evaluation pipelines. For deeper implementation details, please refer to the code comments.

##  Citation

If you find this code or our paper useful in your research, please consider citing (We will provide upon publication...):

```bibtex
@inproceedings{ Toe, E.; Ferrier, L.; Jaafar, F. Enhancing Channel Robustness in LoRa Radio Frequency Fingerprinting through a Physics-Informed
Residual Spectrogram. Pragmatic Cybersecurity 2026, Volume(Issue), Page Number. https://doi.org/10.xxxx/xxx }
```

##  Key Features

*   **PIR Extraction Pipeline**: Deterministic ideal LoRa preamble generation, cross-correlation alignment, and differential arithmetic (via `data_preprocessing.py`).
*   **Deep RFFI Backbone**: Tailored ResNet-18 architecture modified for single-channel (PIR/CIS) or dual-channel (PIR-CIS) input with L2-normalized metric learning output (`models.py`).
*   **Open-Set Metric Learning**: $k$-Nearest Neighbors ($k$-NN) authentication interface for out-of-distribution (Rogue) device rejection.
*   **Zero-Shot Robustness Tracking**: Codebases systematically evaluating mobility, moving objects, and NLOS scenarios.

##  Repository Structure

```text
.
├── data_preprocessing.py      # Core PIR/CIS physics-informed extraction pipeline
├── evaluate_openset.py        # Open-set authentication testing (ROGUE vs LEGIT)
├── models.py                  # ResNet-18 extraction networks & k-NN open-set logic
├── run_all.sh                 # Master execution script orchestrating full pipeline
├── run_openset_pipeline.sh    # Script to evaluate enrollment & rogue detection
├── run_training_pipeline.sh   # Script to train standalone and fusion variants
├── train_closedset.py         # Closed-set ResNet-18 training framework
└── utils.py                   # Generic visualization and logging utilities
```

##  Dataset Download & Setup

This implementation utilizes the public LoRa RFFI dataset collected by Shen et al. 
*   **Dataset Source Link:** [https://ieee-dataport.org/open-access/lorarffidataset](https://ieee-dataport.org/open-access/lorarffidataset)

**Setup Instructions:**
Once downloaded, structure the `.h5` files within a `Dataset/` directory at the root of the project to match the paths expected by the scripts:

```text
Dataset/
├── Train/
│   └── dataset_training_aug.h5        # Devices 1-30 (Closed-set Training)
└── Test/
    ├── dataset_seen_devices.h5        #  Devices 1-30 (Closed-set Testing)
    ├── dataset_other_device_type.h5   # Devices 46-60 (Cross-hardware Testing)
    ├── dataset_residential.h5         # Devices 31-40 (Legit Open-set Enrollment)
    ├── dataset_rogue.h5               # Devices 41-45 (Unseen Rogue Threats)
    └── channel_problem/               # Zero-Shot Channel Environments
        ├── A.h5, B.h5, C.h5           # Static LOS
        ├── D.h5, E.h5, F.h5           # Static NLOS
        ├── B_walk.h5, F_walk.h5       # Dynamic Object Mobility
        └── moving_office.h5, moving_meeting_room.h5 # Transmitter Mobility
```

##  Usage

### One-Click Execution
To run the entire evaluation pipeline exactly as described in the paper (training CIS, PIR, PIR-CIS frameworks, followed by comprehensive open-set capability and channel mobility tests):

```bash
chmod +x run_all.sh
./run_all.sh
```

### Manual Execution

**1. Closed-Set Training**
Train the ResNet-18 feature extractor utilizing either the CIS baseline, the standalone PIR, or the fused PIR-CIS. Models will be saved in the `extractors/` folder.
```bash
python train_closedset.py --method pir --epochs 150 --seed 42
```

**2. Open-Set Authentication & Robustness Evaluation**
Freeze the trained feature extractor, enroll legit devices, evaluate against zero-shot environments, and predict rogue probabilities. Results will be saved to `classifiers/`.
```bash
python evaluate_openset.py --method pir --extractor extractors/pir/best_model.keras --seed 42
```



##  License

The dataset and code are licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License].
