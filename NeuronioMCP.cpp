#include "NeuronioMCP.hpp"
#include <cstdlib>
#include <istream>
#include <ostream>

NeuronioMCP::NeuronioMCP(int tamanho_entrada) {
    this->vies = ((double) rand() / RAND_MAX) * 2 - 1;

    for(int i = 0; i < tamanho_entrada; i++) {
        this->pesos.push_back( ((double) rand() / RAND_MAX) * 2 - 1 ); 
    }
}

double NeuronioMCP::ativacao(double x) {
    return (x > 0) ? x : 0.01 * x;
}

double NeuronioMCP::derivada_ativacao(double x) {
    return (x > 0) ? 1 : 0.01;
}

double NeuronioMCP::avaliar(vector<double> entrada) {
    double soma = this->vies;
    for(int i = 0; i < entrada.size(); i++) {
        soma += entrada[i] * this->pesos[i];
    }

    this->ultima_soma = soma;
    this->ultima_entrada = entrada;
    this->ultima_saida = this->ativacao(soma);
    
    return this->ultima_saida;
}

void NeuronioMCP::calcular_delta(double erro) {
    this->delta_w = erro * this->derivada_ativacao(this->ultima_soma);
}

void NeuronioMCP::atualizar_pesos() {
    double taxa_aprendizagem = 0.01; 

    for(int i = 0; i < this->pesos.size(); i++) {
        this->pesos[i] += taxa_aprendizagem * this->delta_w * this->ultima_entrada[i];
    }

    this->vies += taxa_aprendizagem * this->delta_w;
}

void NeuronioMCP::salvar(ostream& arq) {
    size_t n = this->pesos.size();
    arq.write(reinterpret_cast<const char*>(&n), sizeof(n));
    arq.write(reinterpret_cast<const char*>(this->pesos.data()), n * sizeof(double));
    arq.write(reinterpret_cast<const char*>(&this->vies), sizeof(double));
}

void NeuronioMCP::carregar(istream& arq) {
    size_t n;
    arq.read(reinterpret_cast<char*>(&n), sizeof(n));
    this->pesos.resize(n);
    arq.read(reinterpret_cast<char*>(this->pesos.data()), n * sizeof(double));
    arq.read(reinterpret_cast<char*>(&this->vies), sizeof(double));
}