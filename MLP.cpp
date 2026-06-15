#include "MLP.hpp"
#include <fstream>

MLP::MLP(vector<int> neuronios_por_camada, int tamanho_entrada) { 
    int tamanho_atual = tamanho_entrada; 
    for(int i = 0; i < neuronios_por_camada.size() - 1; i++) { 
        this->camadas.push_back( new CamadaOculta( neuronios_por_camada[i], tamanho_atual ) ); 
        tamanho_atual = neuronios_por_camada[i]; 
    } 
    this->camadas.push_back( new CamadaSaida( neuronios_por_camada.back(), tamanho_atual ) ); 
}

MLP::~MLP() {
    for(auto& camada : this->camadas) {
        delete camada;
    }
}

vector<double> MLP::avaliar(vector<double> entrada) {
    vector<double> saida_i = entrada;
    for (auto& camada : this->camadas) {
        saida_i = camada->avaliar(saida_i);
    }
    return saida_i;
}

void MLP::backward(vector<double> erros)  {
    for(int i = (int)this->camadas.size() - 1; i >= 0; i--) {
        Camada* atual = this->camadas[i];
        Camada* frente = nullptr;
        if(i != this->camadas.size() - 1) {
            frente = this->camadas[i + 1];
        }
        atual->backward(erros, frente);
    }
}

void MLP::aplicar_gradientes() {
    for(auto& camada : this->camadas) {
        camada->atualizar_pesos();
    }
}

void MLP::salvar(const string& caminho) {
    ofstream arq(caminho, ios::binary);

    size_t n_camadas = this->camadas.size();
    arq.write(reinterpret_cast<const char*>(&n_camadas), sizeof(n_camadas));

    for(auto& camada : this->camadas) {
        size_t n_neuronios = camada->neuronios.size();
        size_t n_pesos = camada->neuronios.empty() ? 0 : camada->neuronios[0].pesos.size();

        arq.write(reinterpret_cast<const char*>(&n_neuronios), sizeof(n_neuronios));
        arq.write(reinterpret_cast<const char*>(&n_pesos), sizeof(n_pesos));

        camada->salvar(arq);
    }
}

MLP* MLP::carregar(const string& caminho) {
    ifstream arq(caminho, ios::binary);
    if(!arq.is_open()) return nullptr;

    size_t n_camadas;
    arq.read(reinterpret_cast<char*>(&n_camadas), sizeof(n_camadas));
    if(!arq || n_camadas == 0) return nullptr;

    vector<int> neuronios_por_camada(n_camadas);
    size_t tamanho_entrada = 0;

    for(size_t i = 0; i < n_camadas; i++) {
        size_t n_neuronios, n_pesos;
        arq.read(reinterpret_cast<char*>(&n_neuronios), sizeof(n_neuronios));
        arq.read(reinterpret_cast<char*>(&n_pesos), sizeof(n_pesos));

        neuronios_por_camada[i] = (int)n_neuronios;
        if(i == 0) tamanho_entrada = n_pesos;

        for(size_t j = 0; j < n_neuronios; j++) {
            size_t n_pesos_neuronio;
            arq.read(reinterpret_cast<char*>(&n_pesos_neuronio), sizeof(n_pesos_neuronio));
            arq.seekg((streamoff)(n_pesos_neuronio * sizeof(double) + sizeof(double)), ios::cur);
        }
    }

    if(!arq) return nullptr;

    MLP* rede = new MLP(neuronios_por_camada, (int)tamanho_entrada);

    arq.clear();
    arq.seekg(sizeof(size_t), ios::beg);

    for(size_t i = 0; i < n_camadas; i++) {
        size_t n_neuronios, n_pesos;
        arq.read(reinterpret_cast<char*>(&n_neuronios), sizeof(n_neuronios));
        arq.read(reinterpret_cast<char*>(&n_pesos), sizeof(n_pesos));

        rede->camadas[i]->carregar(arq);
    }

    return rede;
}