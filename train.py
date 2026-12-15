"""
Pipeline de entrenamiento y evaluación para clasificación de nodos.

El modelo recibe el grafo completo (features y aristas de todos los nodos), pero la pérdida solo se 
calcula con las etiquetas de los nodos de entrenamiento y la accuracy se calcula sobre los nodos de 
validación y test.

"""

import random
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from models.gcn import GCN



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


SEED = 0

# Datos

# Descargamos el dataset Cora y lo guardamos en la carpeta data
# Cora: 2708 artículos científicos (nodos), enlaces de citas (aristas),
# 1433 features binarias (bolsa de palabras) y 7 clases (temas).
dataset = Planetoid(root='data', name='Cora')
data = dataset[0]  # el dataset contiene un único grafo


# Modelo y optimizador

set_seed(SEED) 
model = GCN(
    in_dim=dataset.num_features,    
    hidden_dim=64,
    out_dim=dataset.num_classes,    
)

# Adam con weight decay (regularización L2 sobre los pesos)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)


def train():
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
def evaluate(mask):
    """Devuelve la accuracy sobre los nodos indicados por mask (train, val o test)."""
    model.eval()                   # desactiva el dropout
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)       # clase con mayor puntuación
    correct = (pred[mask] == data.y[mask])
    return correct.float().mean().item()




# Bucle de entrenamiento con early stopping

# En cada época evaluamos en validación y nos quedamos con la accuracy de test de la época con mejor 
# accuracy en validación. Si la validación no mejora durante `patience` épocas seguidas, paramos.

max_epochs = 500
patience = 100

best_val_acc = 0.0
test_acc_at_best = 0.0
best_epoch = 0
epochs_without_improvement = 0

for epoch in range(1, max_epochs + 1):
    loss = train()
    val_acc = evaluate(data.val_mask)

    if val_acc > best_val_acc:
        # Nueva mejor época: guardamos su accuracy en test
        best_val_acc = val_acc
        test_acc_at_best = evaluate(data.test_mask)
        best_epoch = epoch
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    # Cada 20 épocas mostramos la evolución
    if epoch % 20 == 0:
        print(f'Época {epoch:3d} | loss {loss:.4f} | val {val_acc:.4f} | '
              f'mejor val {best_val_acc:.4f} (época {best_epoch})')

    if epochs_without_improvement >= patience:
        print(f'Early stopping en la época {epoch}: '
              f'{patience} épocas sin mejorar en validación')
        break

print()
print(f'Mejor época:         {best_epoch}')
print(f'Accuracy validación: {best_val_acc:.4f}')
print(f'Accuracy test:       {test_acc_at_best:.4f}')