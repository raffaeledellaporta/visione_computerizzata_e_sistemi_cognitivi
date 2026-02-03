# Visione computerizzata e sistemi cognitivi
Elaborato Raffaele Della Porta, matricola: 0322500029

# B1 – Explainable AI & Adversarial Attacks

Progetto per l’esame di **Deep Learning Foundations (Python & PyTorch)**  
Corso di Visione Computerizzata e Sistemi Cognitivi

## Obiettivo del progetto
L’obiettivo di questo progetto è analizzare il comportamento di una rete neurale convoluzionale (CNN) 
custom sotto due aspetti fondamentali:

- **Interpretabilità (Explainable AI)**: comprendere quali regioni dell’immagine influenzano maggiormente la decisione del modello tramite l’algoritmo Grad-CAM.
- **Robustezza e sicurezza**: valutare la vulnerabilità del modello ad attacchi adversarial tramite il Fast Gradient Sign Method (FGSM).

L’intero progetto è stato sviluppato senza l’uso di modelli pre-addestrati o librerie XAI black-box, 
in accordo con i vincoli dell’esame.

---

## Dataset
È stato utilizzato il dataset **CIFAR-10**, composto da 60.000 immagini RGB 32×32 suddivise in 10 classi.

### Preprocessing e Data Augmentation
- Normalizzazione dei pixel
- Random Horizontal Flip
- Random Crop con padding

---

## Architettura della Rete
La CNN è stata progettata manualmente utilizzando esclusivamente moduli base di PyTorch.

**Struttura:**
- 3 blocchi Conv2D + ReLU + MaxPooling
- Incremento progressivo dei canali: 32 → 64 → 128
- Global Average Pooling
- Fully Connected finale per la classificazione

Il Global Average Pooling è stato introdotto per rendere più coerente l’interpretazione tramite Grad-CAM.

---

## Training
- Loss Function: Cross-Entropy Loss
- Ottimizzatore: Adam (lr = 0.001)
- Epoche: 10
- Nessun modello pre-addestrato

Durante il training sono stati salvati i pesi del modello per successive fasi di test e analisi.

---

## Explainable AI – Grad-CAM
L’algoritmo Grad-CAM è stato implementato manualmente utilizzando gli hook di PyTorch:

- Hook forward per salvare le feature maps dell’ultimo layer convoluzionale
- Hook backward per salvare i gradienti rispetto alla classe predetta

Le heatmap risultanti mostrano le regioni dell’immagine più rilevanti per la decisione del modello.

---

## Adversarial Attack – FGSM
È stato implementato il Fast Gradient Sign Method (FGSM), che genera esempi adversarial perturbando l’immagine 
di input nella direzione del gradiente della loss.

Formula: x_adv = x + ε · sign(∇ₓ L(θ, x, y))


Sono stati analizzati diversi valori di ε per studiare l’impatto dell’attacco sulle predizioni e sulle mappe Grad-CAM.

---

## Analisi Clean vs Adversarial
Per ciascun esempio sono state visualizzate:
- Immagine originale + Grad-CAM
- Immagine adversarial + Grad-CAM

L’analisi mostra come piccole perturbazioni impercettibili possano alterare significativamente 
l’attenzione interna della rete.

---

## Debugging & Insights
Durante lo sviluppo di Grad-CAM, le heatmap inizialmente risultavano nulle o non informative. 
Il problema è stato ricondotto a un uso improprio di `torch.no_grad()` e alla mancata propagazione dei gradienti 
fino all’input. Correggendo il flusso di backward e assicurando `requires_grad=True` sull’immagine di input, 
il problema è stato risolto.

---

## Struttura del Repository
models/ -> definizione della CNN
data/ -> caricamento e preprocessing del dataset
xai/ -> implementazione Grad-CAM
attacks/ -> implementazione FGSM
utils/ -> metriche e visualizzazioni
train.py -> training del modello
test.py -> valutazione accuracy
explain.py -> Grad-CAM e analisi adversarial


---

## Esecuzione
1. Installare le dipendenze: pip install -r requirements.txt
2. Addestrare il modello: python train.py
3. Valutare il modello: python test.py
4. Visualizzare Grad-CAM e attacco adversarial: python explain.py