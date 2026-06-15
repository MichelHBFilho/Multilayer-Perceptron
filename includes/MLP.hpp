#pragma once
#include "Camada.hpp"
#include <string>

class MLP {
private:
    vector<Camada*> camadas = {};
public:
    MLP(vector<int> neuronios_por_camada, int tamanho_entrada); 
    MLP(const MLP&) = delete; 
    MLP& operator=(const MLP&) = delete;
    ~MLP();

    vector<double> avaliar(vector<double> entrada);

    void backward(vector<double> erros);
    void aplicar_gradientes();

    void salvar(const string& caminho);
    static MLP* carregar(const string& caminho);

};