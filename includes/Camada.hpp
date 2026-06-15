#pragma once
#include "NeuronioMCP.hpp"
#include <vector>
#include <iosfwd>

class Camada {
    public:
    vector<NeuronioMCP> neuronios;
    
    virtual ~Camada() = default;
    virtual void backward(vector<double> erros, Camada* camada_frente = nullptr) = 0;

    Camada(int quantidade_neuronios, int tamanho_entrada);

    vector<double> avaliar(vector<double> entrada);

    void atualizar_pesos();

    void salvar(ostream& arq);
    void carregar(istream& arq);
};

class CamadaOculta : public Camada {
    using Camada::Camada;
    void backward(vector<double> erros, Camada* camada_frente) override;
};

class CamadaSaida : public Camada {
    using Camada::Camada;
    void backward(vector<double> erros, Camada* camada_frente = nullptr) override;
};