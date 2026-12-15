"""
Pipeline de entrenamiento y evaluación para clasificación de nodos.

El modelo recibe el grafo completo (features y aristas de todos los nodos), pero la pérdida solo se 
calcula con las etiquetas de los nodos de entrenamiento y la accuracy se calcula sobre los nodos de 
validación y test.

Para obtener un resultado fiable, entrenamos el modelo varias veces con semillas distintas y 
reportamos la accuracy en test como media ± desviación estándar.

"""

import random
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from models.gcn import GCN



# Hiperparámetros

HIDDEN_DIM = 64          # neuronas de las capas ocultas
LR = 0.01                # learning rate de Adam
WEIGHT_DECAY = 5e-4      # regularización L2 sobre los pesos
MAX_EPOCHS = 500         # máximo de épocas por ejecución
PATIENCE = 100           # épocas sin mejorar en validación antes de parar
SEEDS = list(range(10))  # 10 ejecuciones con semillas 0, 1, ..., 9


# Reproducibilidad

def set_seed(seed):
    """
    Fijamos la semilla de todos los generadores aleatorios que intervienen
    (Python, NumPy y PyTorch), para que la inicialización de los pesos y el
    dropout sean iguales en cada ejecución.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # por si se ejecuta en GPU (por ejemplo en Colab)


# Datos

# Descargamos el dataset Cora y lo guardamos en la carpeta data
# Cora: 2708 artículos científicos (nodos), enlaces de citas (aristas),
# 1433 features binarias (bolsa de palabras) y 7 clases (temas).
dataset = Planetoid(root='data', name='Cora')
data = dataset[0]  # el dataset contiene un único grafo


# Entrenamiento y evaluación

def train(model, optimizer):
    """Realiza una época de entrenamiento y devuelve la pérdida."""
    model.train()                  # activa el dropout
    optimizer.zero_grad()          # reinicia los gradientes de la época anterior

    # Forward sobre el grafo completo: predicción para todos los nodos
    out = model(data.x, data.edge_index)

    # Entropía cruzada calculada solo sobre los nodos de entrenamiento
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])

    loss.backward()                # retropropagación
    optimizer.step()               # actualización de los pesos
    return loss.item()


@torch.no_grad()                   # no se calculan gradientes al evaluar
def evaluate(model, mask):
    """Devuelve la accuracy sobre los nodos indicados por mask (train, val o test)."""
    model.eval()                   # desactiva el dropout
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)       # clase con mayor puntuación
    correct = (pred[mask] == data.y[mask])
    return correct.float().mean().item()


def run(seed):
    """
    Entrenamos un modelo desde cero con la semilla indicada, usando early stopping
    sobre validación.

    Devuelve la mejor accuracy en validación, la accuracy en test en esa época
    y la época en la que se alcanzó.
    """
    # Fijamos la semilla para reproducibilidad
    set_seed(seed)

    model = GCN(
        in_dim=dataset.num_features,
        hidden_dim=HIDDEN_DIM,
        out_dim=dataset.num_classes,
    )

    # Adam con weight decay (regularización L2 sobre los pesos)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Early stopping: en cada época evaluamos en validación y nos quedamos con la accuracy de test
    # de la época con mejor accuracy en validación. Si la validación no mejora durante PATIENCE 
    # épocas seguidas, paramos.
    best_val_acc = 0.0
    test_acc_at_best = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train(model, optimizer)
        val_acc = evaluate(model, data.val_mask)

        if val_acc > best_val_acc:
            # Nueva mejor época: guardamos su accuracy en test
            best_val_acc = val_acc
            test_acc_at_best = evaluate(model, data.test_mask)
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            break

    return best_val_acc, test_acc_at_best, best_epoch


# Programa principal

# Este bloque solo se ejecuta al lanzar `python train.py`, no al importar funciones de este 
# fichero desde otro script (por ejemplo `from train import run`)
if __name__ == '__main__':
    test_accs = []

    for seed in SEEDS:
        val_acc, test_acc, best_epoch = run(seed)
        test_accs.append(test_acc)
        print(f'Semilla {seed} | mejor época {best_epoch:3d} | '
              f'val {val_acc:.4f} | test {test_acc:.4f}')

    test_accs = np.array(test_accs)
    print()
    print(f'GCN en Cora ({len(SEEDS)} ejecuciones): '
          f'{test_accs.mean():.4f} ± {test_accs.std():.4f}')