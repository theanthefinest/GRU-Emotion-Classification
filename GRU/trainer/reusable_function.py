# standalone_emotion_classifier.py
import torch
import torch.nn as nn
from transformers import AutoTokenizer

class GRUCell(nn.Module):
    def __init__ (self, input_size, hidden_size):
        super(GRUCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Initialize Parameters for Weight and Bias

        self.W_r = nn.Parameter(torch.randn(hidden_size, input_size))
        self.U_r = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_r = nn.Parameter(torch.randn(hidden_size))
        
        self.W_z = nn.Parameter(torch.randn(hidden_size, input_size))
        self.U_z = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_z = nn.Parameter(torch.randn(hidden_size))
        
        self.W_h = nn.Parameter(torch.randn(hidden_size, input_size))
        self.U_h = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_h = nn.Parameter(torch.randn(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.zeros_(param)
    
    def forward(self, x, h_prev):
        
        self.x = x
        self.h_prev = h_prev

        # Reset Gate
        self.r = torch.sigmoid(torch.mm(x, self.W_r.t()) + torch.mm(h_prev, self.U_r.t()) + self.b_r)

        # Update Gate
        self.z = torch.sigmoid(torch.mm(x, self.W_z.t()) + torch.mm(h_prev, self.U_z.t()) + self.b_z)

        # Candidate Hidden State
        
        self.h_hat = torch.tanh(torch.mm(x, self.W_h.t()) + torch.mm(self.r * h_prev, self.U_h.t()) + self.b_h)

        # Final updated hidden state

        h_new = (1 -  self.z) * self.h_hat + (self.z * h_prev)

        return h_new
    
class GRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, output_size, num_layers=1):
        super(GRU, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # Create a list of GRU cells for each layer
        self.gru_cells = nn.ModuleList()
        for i in range(num_layers):
            input_size = embedding_dim if i == 0 else hidden_size
            self.gru_cells.append(GRUCell(input_size, hidden_size))

        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len = x.size()
        
        embedded = self.embedding(x)

        h = [torch.zeros(batch_size, self.hidden_size).to(x.device) for _ in range(self.num_layers)]
        
        for t in range(seq_len):
            x_t = embedded[:, t, :]

            for layer in range(self.num_layers):
                h[layer] = self.gru_cells[layer](x_t, h[layer])
                x_t = h[layer] 

        h_last = self.dropout(h[-1])
        out = self.fc(h_last)
        
        return out

class EmotionClassifier:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.labels = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = GRU(
            vocab_size=checkpoint['vocab_size'],
            embedding_dim=checkpoint['embedding_dim'],
            hidden_size=checkpoint['hidden_size'],
            output_size=checkpoint['output_size'],
            num_layers=checkpoint['num_layers']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    def predict(self, text):
        inputs = self.tokenizer(text, padding=True, truncation=True, max_length=256)
        input_ids = torch.tensor([inputs['input_ids']]).to(self.device)
        attention_mask = torch.tensor([inputs['attention_mask']]).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            pred_class = torch.argmax(outputs, dim=1).item()
        
        return self.labels[pred_class]

classifier = EmotionClassifier(r"D:\Club Project\GRU\trainer\model\gru_model_complete.pth")
print(classifier.predict("I'm so excited!"))  