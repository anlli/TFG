from darts.models import RNNModel

def crear_LSTM():
    modelo = RNNModel(
        model='LSTM',           
        input_chunk_length=7,   # Ventana más pequeña
        hidden_dim=32,          # Tamaño oculto más pequeño
        n_rnn_layers=1,         # Solo una capa
        dropout=0.0,            # Sin dropout inicialmente
        batch_size=16,          # Batch size más pequeño
        n_epochs=10,            # Menos épocas para prueba
        training_length=50,     # Longitud de entrenamiento menor
        random_state=42,
        optimizer_kwargs={'lr': 0.001}  # Learning rate específico
    )

    
    return modelo