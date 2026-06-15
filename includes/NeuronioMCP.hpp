#pragma once
#include <vector>
#include <iosfwd>
using namespace std;

class NeuronioMCP {
private:
    vector<double> ultima_entrada = {};
    double ultima_soma = {};
    double ultima_saida = {};
public:
    double delta_w = 0;
    vector<double> pesos = {};
    double vies = 0;

    NeuronioMCP(int tamanho_entrada);
    double avaliar(vector<double> entrada);

    double ativacao(double x);
    double derivada_ativacao(double x);

    void calcular_delta(double erro);
    void atualizar_pesos();

    void salvar(ostream& arq);
    void carregar(istream& arq);
};