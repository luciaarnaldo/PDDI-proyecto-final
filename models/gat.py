"""
Graph Attention Network (GAT)

Como hemos visto en la teoría, En cada capa, cada nodo combina los mensajes de sus vecinos usando 
unos coeficientes de atención aprendidos:

    y_i = σ( Σ_{j ∈ N(i)} α_ij v_j ),    con v_j = W x_j

donde α_ij indica cuánta importancia da el nodo i a su vecino j. Se calculan a partir de las
features de i y j y se normalizan con una softmax sobre los vecinos (son positivos y suman 1).


En GAT los pesos de los vecinos se aprenden (a diferencia de GCN). Esto le permite dar menos peso 
a vecinos poco útiles, lo que puede ayudar en grafos heterofílicos. Aun así, sigue siendo un 
promedio ponderado de los vecinos.

Usamos atención multi-cabeza. En las capas ocultas, `heads` cabezas de atención en paralelo
cuyas salidas se concatenan. En la última capa usamos una sola cabeza  para obtener exactamente 
una puntuación por clase.

"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5, heads=8):
        """
        Parámetros
        in_dim     : número de features de entrada por nodo
        hidden_dim : tamaño total de las capas ocultas (se reparte entre las cabezas)
        out_dim    : número de clases
        num_layers : número de capas GAT
        dropout    : probabilidad de dropout sobre las features y sobre los pesos de atención
        heads      : número de cabezas de atención en las capas ocultas
        """
        super().__init__()
        self.dropout = dropout

        # Cada cabeza tiene hidden_dim / heads neuronas, para que al concatenarlas el tamaño
        # total sea hidden_dim. 
        head_dim = hidden_dim // heads

        self.convs = torch.nn.ModuleList()
        for i in range(num_layers):
            # Entrada de la capa: las features originales en la primera, y la concatenación
            # de las cabezas de la capa anterior en el resto
            in_channels = in_dim if i == 0 else head_dim * heads

            if i < num_layers - 1:
                # Capas ocultas: varias cabezas cuyas salidas se concatenan
                self.convs.append(GATConv(in_channels, head_dim, heads=heads,
                                          concat=True, dropout=dropout))
            else:
                # Última capa: una sola cabeza que devuelve una puntuación por clase
                self.convs.append(GATConv(in_channels, out_dim, heads=1,
                                          concat=False, dropout=dropout))

    def forward(self, x, edge_index):
        """
        x          : features de los nodos, tamaño [N, in_dim]
        edge_index : aristas del grafo, tamaño [2, num_aristas]
        Devuelve los logits (puntuación de cada clase) de cada nodo: [N, out_dim]
        """
        for i, conv in enumerate(self.convs):
            # Dropout como regularización (solo activo en modo entrenamiento)
            x = F.dropout(x, p=self.dropout, training=self.training)
            # Agregación de los vecinos ponderada por los pesos de atención
            x = conv(x, edge_index)
            # ELU en todas las capas excepto la última (es la activación del artículo original)
            if i < len(self.convs) - 1:
                x = F.elu(x)
        return x