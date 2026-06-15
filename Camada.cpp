#include "Camada.hpp"
#include <istream>
#include <ostream>

Camada::Camada(int quantidade_neuronios, int tamanho_entrada) {
    for(int i = 0; i < quantidade_neuronios; i++) {
        this->neuronios.push_back(NeuronioMCP(tamanho_entrada));
    }
}

vector<double> Camada::avaliar(vector<double> entrada) {
    vector<double> saida = {};
    for(NeuronioMCP& neuronio : this->neuronios) {
        saida.push_back(neuronio.avaliar(entrada));
    }
    return saida;
}

void Camada::atualizar_pesos() {
    for(NeuronioMCP& neuronio : this->neuronios) {
        neuronio.atualizar_pesos();
    }
}

void Camada::salvar(ostream& arq) {
    for(NeuronioMCP& neuronio : this->neuronios) {
        neuronio.salvar(arq);
    }
}

void Camada::carregar(istream& arq) {
    for(NeuronioMCP& neuronio : this->neuronios) {
        neuronio.carregar(arq);
    }
}

void CamadaOculta::backward(vector<double> erros, Camada* camada_frente) {
    for(int i = 0; i < this->neuronios.size(); i++) {
        NeuronioMCP& neuronioI = this->neuronios[i];
        double erro_ponderado = 0;
        for(int j = 0; j < camada_frente->neuronios.size(); j++) {
            NeuronioMCP& neuronioJ = camada_frente->neuronios[j];
            erro_ponderado += neuronioJ.delta_w * neuronioJ.pesos[i];
        }
        neuronioI.calcular_delta(erro_ponderado);
    }
}

void CamadaSaida::backward(vector<double> erros, Camada* camada_frente) {
    for(int i = 0; i < erros.size(); i++) {
        this->neuronios[i].calcular_delta(erros[i]);
    }
}