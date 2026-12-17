#include <QApplication>
#include <components/basicinput/Button.h>
#include <components/basicinput/ComboBox.h>
#include <components/navigation/Pivot.h>
#include <components/textfields/LineEdit.h>
#include <QBoxLayout>
#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QProcess>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStandardPaths>
#include <QStyle>
#include <QTabBar>
#include <QTabWidget>
#include <QTcpSocket>
#include <QTextEdit>
#include <QTextStream>
#include <QTimer>
#include <QUrl>
#include <QUuid>
#include <QVBoxLayout>
#include <QWebSocket>
#include <QWidget>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

using Obj = QJsonObject;

class Plot : public QWidget {
public:
  QVector<QJsonArray> data;
  Obj lot;
  std::function<void(double)> mark;

  Plot() {
    setMinimumHeight(280);
    setAttribute(Qt::WA_OpaquePaintEvent);
  }

  QRectF area() const { return QRectF(72, 28, width() - 102, height() - 78); }

  double horizon() const {
    double h = 1.0;
    if (!data.isEmpty())
      h = std::max(h, data.back()[0].toDouble());
    h = std::max(h, lot.value("pre_alert").toDouble(-1.0));
    h = std::max(h, lot.value("forecast").toDouble(-1.0));
    h = std::max(h, lot.value("forecast_high").toDouble(-1.0));
    h = std::max(h, lot.value("alarm").toDouble(-1.0));
    auto annotations = lot["annotations"].toArray();
    if (!annotations.empty())
      h = std::max(h, annotations.last().toObject()["s"].toDouble(-1.0));
    return h;
  }

  void mouseDoubleClickEvent(QMouseEvent *e) override {
    if (!mark || !area().contains(e->position()))
      return;
    double tClick = (e->position().x() - area().left()) / area().width() * horizon();
    double endS = lot.value("end").toDouble(-1.0);
    if (endS > 0.0 && tClick > endS)
      return;
    mark(std::max(0.0, tClick));
  }

  void paintEvent(QPaintEvent *) override {
    QPainter p(this);
    p.fillRect(rect(), QColor("#101b1a"));
    p.setRenderHint(QPainter::Antialiasing);
    auto a = area();
    double lo = std::numeric_limits<double>::max(), hi = 0;
    for (auto v : data)
      for (int c = 1; c <= 3; c++)
        if (v[c].toDouble() > 0) {
          lo = std::min(lo, v[c].toDouble());
          hi = std::max(hi, v[c].toDouble());
        }
    if (lo == std::numeric_limits<double>::max())
      lo = 0;
    if (hi <= lo)
      hi = lo + 1;
    double pad = (hi - lo) * .08;
    lo = std::max(0., lo - pad);
    hi += pad;
    auto x = [&](double t) { return a.left() + a.width() * t / horizon(); };

    for (int i = 0; i <= 4; i++) {
      double y = a.bottom() - a.height() * i / 4;
      p.setPen(QColor("#263b37"));
      p.drawLine(QPointF(a.left(), y), QPointF(a.right(), y));
      p.setPen(QColor("#93a69f"));
      p.drawText(2, int(y), QString::number(lo + (hi - lo) * i / 4, 'g', 4));
    }

    // Faixa do intervalo provável que encolhe (Evangelion)
    double fLow = lot.value("forecast_low").toDouble(-1.0);
    double fHigh = lot.value("forecast_high").toDouble(-1.0);
    if (fLow >= 0 && fHigh > fLow) {
      double x1 = std::clamp(x(fLow), a.left(), a.right());
      double x2 = std::clamp(x(fHigh), a.left(), a.right());
      p.fillRect(QRectF(x1, a.top(), std::max(2.0, x2 - x1), a.height()),
                 QColor(255, 255, 255, 26));
    }

    QColor colors[] = {QColor("#fd8882"), QColor("#87dca3"), QColor("#72bfff")};
    for (int c = 1; c <= 3; c++) {
      QPainterPath line;
      bool first = true;
      for (auto v : data) {
        if (v[c].toDouble() <= 0) {
          first = true;
          continue;
        }
        QPointF pt(x(v[0].toDouble()), a.bottom() - a.height() *
                                                        (v[c].toDouble() - lo) /
                                                        (hi - lo));
        if (first)
          line.moveTo(pt);
        else
          line.lineTo(pt);
        first = false;
      }
      p.setPen(QPen(colors[c - 1], 2.5));
      p.drawPath(line);
    }

    auto marker = [&](double t, QColor color, Qt::PenStyle style) {
      if (t < 0)
        return;
      p.setPen(QPen(color, 2, style));
      p.drawLine(QPointF(x(t), a.top()), QPointF(x(t), a.bottom()));
    };
    marker(lot.value("pre_alert").toDouble(-1), QColor("#f5a623"), Qt::DotLine);
    marker(lot.value("forecast").toDouble(-1), Qt::white, Qt::DashLine);
    marker(lot.value("alarm").toDouble(-1), Qt::yellow, Qt::SolidLine);
    auto annotations = lot["annotations"].toArray();
    if (!annotations.empty())
      marker(annotations.last().toObject()["s"].toDouble(), Qt::magenta,
             Qt::DashDotLine);

    p.setPen(QColor("#93a69f"));
    p.drawText(QRectF(a.left(), height() - 34, a.width(), 22), Qt::AlignCenter,
               QString("TEMPO DE PROCESSO     0 s                              "
                       "        %1 s (%2 min)")
                   .arg(horizon(), 0, 'f', 0)
                   .arg(horizon() / 60.0, 0, 'f', 1));
  }
};

class Window : public QWidget {
  QProcess stationProcess;
  bool spawnedLocalStation = false;
  QWebSocket ws;
  QTimer poll;
  fluent::textfields::LineEdit addr, key;
  QLabel status, info, diagnostic;
  fluent::basicinput::ComboBox recipes, lots;
  fluent::basicinput::ComboBox managementRecipes;
  QComboBox objectiveMode;
  QCheckBox useGenetic{"Algoritmo Genético (--genetic)"};
  QSpinBox gaPop, gaGenerations, gaMaxMinutes;
  QPushButton *calibrateButton = nullptr;
  Plot plot;
  QTextEdit report;
  Obj catalog, history;
  bool pending = false, connecting = false, wasCalibrating = false;
  QString requestOp;
  QString running, shown, disconnectedLot, recoveredLot, device;
  double lastAlarm = -1;
  int sensorPeriod = 1;
  QPushButton link{"Iniciar estação local"};
  QSpinBox duration;

  static QString findRepoRoot() {
    QStringList candidates = {
        QCoreApplication::applicationDirPath(),
        QCoreApplication::applicationDirPath() + "/..",
        QCoreApplication::applicationDirPath() + "/../..",
#ifdef EVANGELION_ROOT_DIR
        QStringLiteral(EVANGELION_ROOT_DIR),
#endif
    };
    for (const auto &c : candidates) {
      QDir d(c);
      if (d.exists("run_station.py"))
        return d.canonicalPath();
    }
    return {};
  }

  static bool isLocalPortOpen(const QString &host, quint16 port) {
    QTcpSocket probe;
    probe.connectToHost(host, port);
    bool ok = probe.waitForConnected(200);
    probe.abort();
    return ok;
  }

  static QLabel *makePlotLegend() {
    auto *lbl = new QLabel(
        "<span style='color:#fd8882;font-weight:700;'>● Vermelho</span>"
        "&nbsp;&nbsp;&nbsp;"
        "<span style='color:#87dca3;font-weight:700;'>● Verde</span>"
        "&nbsp;&nbsp;&nbsp;"
        "<span style='color:#72bfff;font-weight:700;'>● Azul</span>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
        "<span style='color:#ffffff;font-weight:700;'>┆ Previsão de corte</span>"
        "&nbsp;&nbsp;&nbsp;"
        "<span style='color:#cfd8d4;font-weight:700;'>█ Faixa provável</span>"
        "&nbsp;&nbsp;&nbsp;"
        "<span style='color:#f5a623;font-weight:700;'>· Pré-alerta</span>"
        "&nbsp;&nbsp;&nbsp;"
        "<span style='color:#ffeb3b;font-weight:700;'>━ Alerta (cortar)</span>"
        "&nbsp;&nbsp;&nbsp;"
        "<span style='color:#ff55ff;font-weight:700;'>┆ Corte real</span>");
    lbl->setTextFormat(Qt::RichText);
    lbl->setWordWrap(true);
    lbl->setStyleSheet(
        "background:#182826;border-radius:8px;padding:7px 12px;font-size:12px;");
    lbl->setToolTip(
        "Vermelho / Verde / Azul: canais ópticos do sensor.\n"
        "Previsão de corte (branco): instante estimado para o corte.\n"
        "Faixa provável (sombreado): intervalo de incerteza que encolhe até o corte.\n"
        "Pré-alerta (laranja): aviso antecipado (~3,5 min antes do corte).\n"
        "Alerta (amarelo): comando de corte dentro da faixa prevista.\n"
        "Corte real (magenta): marcação manual do operador ou anotação do ensaio.");
    return lbl;
  }

  void updateStatusStyle(bool isConnected, bool isAlarm) {
    if (status.property("connected").toBool() == isConnected &&
        status.property("alarm").toBool() == isAlarm)
      return;
    status.setProperty("connected", isConnected);
    status.setProperty("alarm", isAlarm);
    if (status.style()) {
      status.style()->unpolish(&status);
      status.style()->polish(&status);
    }
    status.update();
  }

  void stopLocalStation() {
    if (spawnedLocalStation &&
        stationProcess.state() != QProcess::NotRunning) {
      stationProcess.terminate();
      if (!stationProcess.waitForFinished(1500))
        stationProcess.kill();
    }
    spawnedLocalStation = false;
  }

  void send(Obj q) {
    if (ws.state() != QAbstractSocket::ConnectedState) {
      QMessageBox::warning(
          this, "Estação desconectada",
          "Conecte-se à estação antes de enviar este comando.");
      return;
    }
    if (q["op"] != "status" && q["op"] != "read")
      requestOp = q["op"].toString();
    if (q["op"] == "calibrate")
      status.setText("Iniciando calibração Evangelion...");
    q["key"] = key.text();
    q["request"] = QUuid::createUuid().toString();
    ws.sendTextMessage(QJsonDocument(q).toJson(QJsonDocument::Compact));
  }

  static void options(QComboBox &box, QStringList names) {
    QString old = box.currentText();
    QStringList before;
    for (int i = 0; i < box.count(); ++i)
      before << box.itemText(i);
    if (before == names)
      return;
    QSignalBlocker block(box);
    box.clear();
    box.addItems(names);
    if (names.contains(old))
      box.setCurrentText(old);
  }

  void refresh() {
    if (!pending) {
      pending = true;
      send({{"op", "status"}});
    }
  }

  void read() {
    if (shown.isEmpty())
      return;
    send({{"op", "read"}, {"lot", shown}, {"from", plot.data.size()}});
  }

  void receive(QString message) {
    Obj j = QJsonDocument::fromJson(message.toUtf8()).object();
    auto op = j["op"].toString();
    if (!j["ok"].toBool()) {
      pending = false;
      status.setText(j["error"].toString());
      QMessageBox::warning(this, "Não foi possível concluir",
                           j["error"].toString());
      return;
    }
    if (op == "status") {
      pending = false;
      if (device != j["device"].toString()) {
        shown.clear();
        plot.data.clear();
        device = j["device"].toString();
      }
      catalog = j["recipes"].toObject();
      sensorPeriod = j["period_s"].toInt(1);
      history = j["lots"].toObject();
      running = j["running"].toString();

      // Acompanhamento de calibração assíncrona (Router / Genético)
      bool isCalibrating = j["calibrating"].toBool(false);
      QString calProgress = j["calibration_progress"].toString();
      QString calError = j["calibration_error"].toString();
      if (calibrateButton)
        calibrateButton->setEnabled(!isCalibrating);
      if (isCalibrating) {
        wasCalibrating = true;
        status.setText(calProgress.isEmpty()
                           ? "Calibração Evangelion em andamento..."
                           : calProgress);
      } else if (wasCalibrating) {
        wasCalibrating = false;
        if (!calError.isEmpty()) {
          status.setText("Falha na calibração");
          QMessageBox::warning(this, "Erro na calibração", calError);
        } else {
          status.setText("Conectado");
          QMessageBox::information(
              this, "Estação Evangelion",
              calProgress.isEmpty() ? "Calibração concluída!" : calProgress);
        }
      }

      QStringList names;
      for (auto name : catalog.keys())
        if (!catalog[name].toObject()["archived"].toBool())
          names << name;
      options(recipes, names);
      options(managementRecipes, names);
      managementRecipes.setCurrentText(recipes.currentText());
      recipes.setEnabled(!names.isEmpty());
      options(lots, history.keys());
      if (!running.isEmpty())
        lots.setCurrentText(running);
      if (shown != lots.currentText()) {
        shown = lots.currentText();
        plot.data.clear();
      }
      plot.lot = history[shown].toObject();
      auto l = plot.lot;
      if (!disconnectedLot.isEmpty()) {
        if (history[disconnectedLot].toObject()["alarm"].toDouble(-1) >= 0 &&
            lastAlarm < 0)
          recoveredLot = disconnectedLot;
        disconnectedLot.clear();
      }

      QString stage = l["stage"].toString();
      double alarmVal = l["alarm"].toDouble(-1);
      double fcVal = l["forecast"].toDouble(-1);
      double fcLow = l["forecast_low"].toDouble(-1);
      double fcHigh = l["forecast_high"].toDouble(-1);
      updateStatusStyle(true, alarmVal >= 0 || stage == "PRE_ALERTA");
      QString statusText;
      if (alarmVal >= 0) {
        statusText = QString(shown == recoveredLot
                                 ? "ALERTA aos %1 s (recuperado após reconexão)"
                                 : "ALERTA DE CORTE aos %1 s (%2 min)")
                         .arg(alarmVal, 0, 'f', 0)
                         .arg(alarmVal / 60.0, 0, 'f', 2);
      } else if (fcVal >= 0) {
        statusText = QString("%1Corte previsto aos %2 s (%3 min)")
                         .arg(stage == "PRE_ALERTA" ? "PRÉ-ALERTA • " : "")
                         .arg(fcVal, 0, 'f', 0)
                         .arg(fcVal / 60.0, 0, 'f', 2);
        if (fcLow >= 0 && fcHigh > fcLow)
          statusText += QString(" [%1–%2 s]")
                            .arg(fcLow, 0, 'f', 0)
                            .arg(fcHigh, 0, 'f', 0);
      } else {
        statusText = "Em observação";
      }

      info.setText(
          QString("%1    •    %2 s (%3 min)    •    %4    •    %5%6")
              .arg(shown)
              .arg(l["end"].toDouble(), 0, 'f', 0)
              .arg(l["end"].toDouble() / 60.0, 0, 'f', 1)
              .arg(statusText)
              .arg(l["sensor_ok"].toBool() ? "Sinal válido"
                                           : "Sem sinal válido")
              .arg(l["synthetic"].toBool() ? "    •    SÉRIE SINTÉTICA DE TESTE"
                                           : ""));

      Obj recipe = catalog[recipes.currentText()].toObject();
      QStringList overview;
      int compatibleLots = 0;
      if (!recipe.isEmpty()) {
        overview << QString("%1  •  %2 °C  •  %3 mL/L de coalho")
                        .arg(recipes.currentText())
                        .arg(recipe["temperature"].toDouble())
                        .arg(recipe["rennet"].toDouble());
        overview << QString("Janela de corte ±%1 s. Versão ativa: %2.")
                        .arg(recipe["tol"].toDouble())
                        .arg(recipe["active"].toInt());
        for (auto item : history) {
          auto lot = item.toObject();
          if (lot["recipe"] == recipe["id"] && lot["state"] == "closed" &&
              lot["annotations"].isArray() &&
              !lot["annotations"].toArray().isEmpty() &&
              lot["faults"].toInt() == 0 && lot["count"].toInt() >= 10)
            ++compatibleLots;
        }
        overview << QString(
                        "Lotes anotados válidos: %1 (mínimo Evangelion: 3; "
                        "recomendado: 5+).")
                        .arg(compatibleLots);
        if (compatibleLots < 3)
          overview << "Para calibrar, importe uma pasta de receita ou encerre "
                      "e anote ao menos 3 coletas válidas desta receita.";

        const QStringList legacyAlgorithms = {
            "Mediana histórica", "Limiar adaptativo", "Inclinação suavizada",
            "CUSUM", "Ridge"};
        int n = 0;
        QJsonArray versions = recipe["versions"].toArray();
        for (auto item : versions) {
          auto version = item.toObject();
          auto score = version["validation"].toObject();
          ++n;
          if (version.contains("winner_id") ||
              version["engine"].toString() == "evangelion") {
            QString prepName = version["winner_prep"].toObject()["name"].toString();
            overview << QString(
                            "v%1  ·  [%2/%3] %4  ·  %5  ·  canal %6  ·  %7 lotes  "
                            "·  MAE %8 s (%9 min)  ·  h2 %10 min  ·  P90 %11 s  "
                            "·  <=1m %12%  ·  ±%13s %14%  ·  Cob %15%  ·  Miss %16%  "
                            "·  Score %17")
                            .arg(n)
                            .arg(version["winner_source"].toString("ROUTER"))
                            .arg(version["objective_mode"].toString("precisao"))
                            .arg(version["winner_id"].toString())
                            .arg(version["validation_mode"].toString("LOO"))
                            .arg(version["primary_channel"].toString("?"))
                            .arg(score["lots"].toInt())
                            .arg(score["mae_s"].toDouble(), 0, 'f', 1)
                            .arg(score["mae_min"].toDouble(), 0, 'f', 2)
                            .arg(score["mae_h2_min"].toDouble(), 0, 'f', 2)
                            .arg(score["p90_s"].toDouble(), 0, 'f', 1)
                            .arg(score["within_1m_pct"].toDouble(), 0, 'f', 0)
                            .arg(version["tolerance_s"].toDouble(recipe["tol"].toDouble()), 0, 'f', 0)
                            .arg(score["within"].toDouble() * 100.0, 0, 'f', 0)
                            .arg(score["coverage"].toDouble() * 100.0, 0, 'f', 0)
                            .arg(score["miss_pct"].toDouble(), 0, 'f', 0)
                            .arg(score["composite_score"].toDouble(), 0, 'f',
                                 2);
            if (!prepName.isEmpty())
              overview << QString("    ↳ Pré-processamento: %1  ·  Relógio fixo superado: %2")
                              .arg(prepName)
                              .arg(version["beat_fixed_clock"].toBool(true) ? "SIM" : "NÃO");
            if (version["genetic"].isObject()) {
              auto ga = version["genetic"].toObject();
              overview << QString(
                              "    ↳ Genético: %1 genomas em %2 s · melhor GA "
                              "%3 (score %4) vs Router (score %5)")
                              .arg(ga["total_unique_evaluated"].toInt())
                              .arg(ga["elapsed_sec"].toDouble(), 0, 'f', 1)
                              .arg(ga["best_ga_id"].toString())
                              .arg(ga["best_ga_score"].toDouble(), 0, 'f', 2)
                              .arg(version["router_best_score"].toDouble(), 0,
                                   'f', 2);
            }
            if (version["prospective"].isObject()) {
              auto pros = version["prospective"].toObject();
              if (pros["exploratory"].toBool())
                overview << "    ↳ Liberação exploratória (sem novos lotes "
                            "cegos pós-calibração).";
              else
                overview << QString(
                                "    ↳ Validação prospectiva: %1/%2 lotes "
                                "dentro da janela (cob %3% · MAE %4 s)%5")
                                .arg(pros["hits"].toInt())
                                .arg(pros["lots"].toInt())
                                .arg(pros["coverage"].toDouble(1.0) * 100.0, 0, 'f', 0)
                                .arg(pros["mae_s"].toDouble(), 0, 'f', 1)
                                .arg(pros.contains("meets_criteria") &&
                                             !pros["meets_criteria"].toBool()
                                         ? " [ABAIXO DA META]"
                                         : "");
            }
          } else {
            overview << QString("v%1  ·  %2  ·  %3 lotes  ·  cobertura %4%  ·  "
                                "dentro da janela %5%  ·  MAE %6 s")
                            .arg(n)
                            .arg(legacyAlgorithms.value(
                                version["model"].toObject()["strategy"].toInt()))
                            .arg(score["lots"].toInt())
                            .arg(score["coverage"].toDouble() * 100, 0, 'f', 1)
                            .arg(score["within"].toDouble() * 100, 0, 'f', 1)
                            .arg(score["mae_s"].isDouble()
                                     ? QString::number(
                                           score["mae_s"].toDouble(), 'f', 1)
                                     : "—");
          }
        }
        if (!versions.isEmpty()) {
          auto latest = versions.last().toObject();
          auto ranking = latest["ranking"].toArray();
          if (!ranking.isEmpty()) {
            overview << "";
            overview << "Ranking da última calibração (Top candidatos Evangelion):";
            int pos = 0;
            QString winId = latest["winner_id"].toString();
            for (auto rItem : ranking) {
              auto c = rItem.toObject();
              ++pos;
              QString cid = c["candidate_id"].toString();
              overview << QString(
                              "  %1. [%2] %3%4  ·  Score %5  ·  MAE %6m  ·  h2 %7m  "
                              "·  P90 %8m  ·  <=1m %9%  ·  Miss %10%")
                              .arg(pos)
                              .arg(c["source"].toString("ROUTER"))
                              .arg(cid)
                              .arg(cid == winId ? " ★" : "")
                              .arg(c["composite_score"].toDouble(), 0, 'f', 2)
                              .arg(c["mae_min"].toDouble(), 0, 'f', 2)
                              .arg(c["mae_h2_min"].toDouble(), 0, 'f', 2)
                              .arg(c["p90_min"].toDouble(), 0, 'f', 2)
                              .arg(c["within_1m_pct"].toDouble(), 0, 'f', 0)
                              .arg(c["miss_pct"].toDouble(), 0, 'f', 0);
            }
          }
          auto alerts = latest["alerts"].toArray();
          if (!alerts.isEmpty()) {
            overview << "";
            overview << "Alertas da última calibração:";
            for (auto aItem : alerts)
              overview << "  • " + aItem.toString();
          }
        }

        int annotated = 0, hits = 0;
        for (auto lot : history) {
          auto v = lot.toObject();
          auto labels = v["annotations"].toArray();
          if (v["recipe"] == recipe["id"] && v["state"] == "closed" &&
              v["version"].toInt() > 0 && v["version"] == recipe["active"] &&
              !labels.isEmpty()) {
            ++annotated;
            double alarm = v["alarm"].toDouble(-1);
            if (alarm >= 0 &&
                std::abs(alarm - labels.last().toObject()["s"].toDouble()) <=
                    recipe["tol"].toDouble())
              ++hits;
          }
        }
        if (annotated) {
          overview << QString(
                          "Produção anotada: %1 de %2 lotes dentro da janela.")
                          .arg(hits)
                          .arg(annotated);
          if (hits < recipe["within"].toDouble() * annotated)
            overview << "Revisar calibração: desempenho em produção abaixo do "
                        "limite da receita.";
        }
      }
      report.setPlainText(overview.join("\n"));

      QString diagText =
          QString("Estação %1   ·   Aquisição a cada %2 s   ·   Armazenamento "
                  "livre %3 KiB")
              .arg(j["device"].toString("evangelion-local"))
              .arg(j["period_s"].toInt())
              .arg(j["free_bytes"].toDouble() / 1024, 0, 'f', 0);
      if (isCalibrating && !calProgress.isEmpty())
        diagText += "   ·   " + calProgress;
      if (j.contains("calibration_peak_bytes"))
        diagText +=
            QString("   ·   Pico adicional na calibração %1 KiB")
                .arg(j["calibration_peak_bytes"].toDouble() / 1024, 0, 'f', 0);
      diagnostic.setText(diagText);

      if (j["storage_fault"].toBool())
        status.setText("Falha de armazenamento. Verifique a estação.");
      plot.update();
      if (plot.data.size() < l["count"].toInt())
        read();
    } else if (op == "read" && j["lot"].toString() == shown &&
               j["from"].toInt() == plot.data.size()) {
      for (auto row : j["rows"].toArray())
        plot.data.append(row.toArray());
      plot.update();
      if (!j["rows"].toArray().empty() &&
          plot.data.size() < plot.lot["count"].toInt())
        read();
    } else if (op == "calibrate" && j["started"].toBool()) {
      wasCalibrating = true;
      if (calibrateButton)
        calibrateButton->setEnabled(false);
      status.setText("Calibração Evangelion iniciada...");
      requestOp.clear();
      refresh();
    } else if (op != "read") {
      QString doneMsg =
          requestOp == "recipe"          ? "Receita salva"
          : requestOp == "calibrate"     ? "Calibração concluída"
          : requestOp == "import_folder"
              ? QString("Pasta importada: %1 (%2 lotes novos)")
                    .arg(j["recipe"].toString())
                    .arg(j["imported_lots"].toInt())
          : requestOp == "release" && j["exploratory"].toBool()
              ? "Versão liberada em modo exploratório"
          : requestOp == "release" && !j["prospective_warning"].toString().isEmpty()
              ? QString("Versão liberada com aviso: %1")
                    .arg(j["prospective_warning"].toString())
              : "Operação concluída";
      status.setText(doneMsg);
      QMessageBox::information(this, "Estação", doneMsg);
      requestOp.clear();
      refresh();
    }
  }

  void replayCsv() {
    QString path = QFileDialog::getOpenFileName(
        this, "Reproduzir série", {},
        "Séries (*.csv *.txt);;Todos os arquivos (*.*)");
    QFile input(path);
    if (!input.open(QIODevice::ReadOnly | QIODevice::Text))
      return;
    QTextStream stream(&input);

    // Aceita tanto CSV da estação (`time_s,red,green,blue`) quanto logs do
    // Evangelion (`t(min);Red;Green;Blue`, com cabeçalho opcional ===== LOG =====)
    QString headerLine;
    QChar sep = ',';
    bool isMinutes = false;
    while (!stream.atEnd()) {
      QString line = stream.readLine().trimmed();
      if (line.isEmpty())
        continue;
      QChar candSep = line.count(';') >= line.count(',') ? ';' : ',';
      QStringList cols = line.split(candSep);
      bool hasTimeCol = false;
      for (const auto &rawCol : cols) {
        QString col = rawCol.trimmed().toLower();
        if (col == "time_s" || col == "t(s)" || col == "tempo_s" ||
            col == "t(min)" || col == "time_min" || col == "tempo" ||
            col == "time" || col == "t") {
          hasTimeCol = true;
          break;
        }
      }
      if (hasTimeCol) {
        headerLine = line;
        sep = candSep;
        break;
      }
    }
    if (headerLine.isEmpty()) {
      QMessageBox::warning(
          this, "Série",
          "Cabeçalho de tempo não encontrado (esperado time_s ou t(min)).");
      return;
    }

    QStringList header = headerLine.split(sep);
    int t = -1, r = -1, g = -1, b = -1;
    int cStage = -1, cFc = -1, cFcLow = -1, cFcHigh = -1;
    int cPre = -1, cAlarm = -1, cCut = -1;
    for (int i = 0; i < header.size(); ++i) {
      QString col = header[i].trimmed().toLower();
      if (col == "time_s" || col == "t(s)" || col == "tempo_s") {
        t = i;
        isMinutes = false;
      } else if (col == "t(min)" || col == "time_min" || col == "tempo" ||
                 col == "time" || col == "t") {
        t = i;
        isMinutes = true;
      } else if (col == "red" || col == "r" || col == "vermelho") {
        r = i;
      } else if (col == "green" || col == "g" || col == "verde") {
        g = i;
      } else if (col == "blue" || col == "b" || col == "azul") {
        b = i;
      } else if (col == "stage" || col == "estagio") {
        cStage = i;
      } else if (col == "forecast_s" || col == "forecast") {
        cFc = i;
      } else if (col == "forecast_low_s" || col == "forecast_low") {
        cFcLow = i;
      } else if (col == "forecast_high_s" || col == "forecast_high") {
        cFcHigh = i;
      } else if (col == "pre_alert_s" || col == "pre_alert") {
        cPre = i;
      } else if (col == "alarm_s" || col == "alarm") {
        cAlarm = i;
      } else if (col == "cut_annotated_s" || col == "cut_s") {
        cCut = i;
      }
    }
    if (t < 0 || (r < 0 && g < 0 && b < 0)) {
      QMessageBox::warning(
          this, "Série",
          "Colunas de tempo e ao menos um canal RGB obrigatórias.");
      return;
    }

    const bool hasDynamicState = (cStage >= 0 || cFc >= 0 || cFcLow >= 0 ||
                                  cFcHigh >= 0 || cPre >= 0 || cAlarm >= 0 ||
                                  cCut >= 0);

    auto parseOptDouble = [](const QStringList &fields, int colIdx) -> double {
      if (colIdx < 0)
        return -1.0;
      bool ok = false;
      double val = fields.value(colIdx).trimmed().toDouble(&ok);
      return ok ? val : -1.0;
    };

    QVector<QJsonArray> rows;
    QVector<Obj> frameLots;
    double last = -1;
    while (!stream.atEnd()) {
      QString line = stream.readLine().trimmed();
      if (line.isEmpty())
        continue;
      auto fields = line.split(sep);
      bool okT = false;
      double tVal = fields.value(t).trimmed().toDouble(&okT);
      if (!okT)
        continue;
      double seconds = isMinutes ? tVal * 60.0 : tVal;
      if (seconds <= last)
        continue;
      double rVal = r >= 0 ? fields.value(r).trimmed().toDouble() : 0.0;
      double gVal = g >= 0 ? fields.value(g).trimmed().toDouble() : 0.0;
      double bVal = b >= 0 ? fields.value(b).trimmed().toDouble() : 0.0;
      rows.append({seconds, rVal, gVal, bVal});
      if (hasDynamicState) {
        Obj frame;
        frame["end"] = seconds;
        frame["stage"] =
            cStage >= 0 ? fields.value(cStage).trimmed() : QString("AGUARDANDO");
        frame["forecast"] = parseOptDouble(fields, cFc);
        frame["forecast_low"] = parseOptDouble(fields, cFcLow);
        frame["forecast_high"] = parseOptDouble(fields, cFcHigh);
        frame["pre_alert"] = parseOptDouble(fields, cPre);
        frame["alarm"] = parseOptDouble(fields, cAlarm);
        double cutS = parseOptDouble(fields, cCut);
        if (cutS >= 0.0 && seconds >= cutS) {
          QJsonArray anns;
          anns.append(Obj{{"s", cutS}});
          frame["annotations"] = anns;
        }
        frameLots.append(frame);
      }
      last = seconds;
    }
    if (rows.isEmpty()) {
      QMessageBox::warning(this, "Série", "Nenhuma amostra válida encontrada.");
      return;
    }

    QDialog d(this);
    d.resize(1040, 560);
    d.setWindowTitle("Reprodução • " + QFileInfo(path).fileName());
    QVBoxLayout layout(&d);

    QLabel replayInfo;
    replayInfo.setStyleSheet(
        "background:#edf3ed;border-radius:10px;padding:10px 12px;"
        "color:#345242;font-weight:600;");
    layout.addWidget(&replayInfo);

    Plot chart;
    Obj staticLot;
    if (!hasDynamicState) {
      QFile metadata(path + ".json");
      if (metadata.open(QIODevice::ReadOnly))
        staticLot = QJsonDocument::fromJson(metadata.readAll()).object();
      chart.lot = staticLot;
    }
    layout.addWidget(&chart, 1);

    layout.addWidget(makePlotLegend());

    auto *controls = new QHBoxLayout;
    controls->addWidget(new QLabel("Velocidade:"));
    QComboBox speed;
    const double totalDur = std::max(1.0, rows.back()[0].toDouble());
    const double autoSpeed = std::max(1.0, totalDur / 60.0);
    speed.addItem(
        QString("~1 min (%1×)").arg(autoSpeed, 0, 'f', 1), autoSpeed);
    speed.addItem("1× (tempo real)", 1.0);
    speed.addItem("10×", 10.0);
    speed.addItem("30×", 30.0);
    speed.addItem("60×", 60.0);
    speed.addItem("120×", 120.0);
    speed.setCurrentIndex(totalDur >= 120.0 ? 0 : 2);
    controls->addWidget(&speed);
    QPushButton pauseBtn("Pausar");
    QPushButton restartBtn("Reiniciar");
    controls->addWidget(&pauseBtn);
    controls->addWidget(&restartBtn);
    controls->addStretch();
    layout.addLayout(controls);

    auto updateReplayInfo = [&](double curS) {
      const Obj &l = chart.lot;
      QString st = l["stage"].toString();
      double al = l.value("alarm").toDouble(-1.0);
      double pre = l.value("pre_alert").toDouble(-1.0);
      double fc = l.value("forecast").toDouble(-1.0);
      double lo = l.value("forecast_low").toDouble(-1.0);
      double hi = l.value("forecast_high").toDouble(-1.0);
      QString stateTxt;
      if (al >= 0.0) {
        stateTxt = QString("ALERTA DE CORTE aos %1 s (%2 min)")
                       .arg(al, 0, 'f', 0)
                       .arg(al / 60.0, 0, 'f', 2);
      } else if (fc >= 0.0) {
        stateTxt = QString("%1Corte previsto aos %2 s (%3 min)")
                       .arg((st == "PRE_ALERTA" || pre >= 0.0) ? "PRÉ-ALERTA • "
                                                               : "")
                       .arg(fc, 0, 'f', 0)
                       .arg(fc / 60.0, 0, 'f', 2);
        if (lo >= 0.0 && hi > lo)
          stateTxt += QString(" [%1–%2 s]").arg(lo, 0, 'f', 0).arg(hi, 0, 'f', 0);
      } else {
        stateTxt = "Em observação";
      }
      auto anns = l["annotations"].toArray();
      if (!anns.isEmpty()) {
        double cutS = anns.last().toObject()["s"].toDouble(-1.0);
        if (cutS >= 0.0)
          stateTxt += QString("   •   Corte real: %1 s (%2 min)")
                          .arg(cutS, 0, 'f', 0)
                          .arg(cutS / 60.0, 0, 'f', 2);
      }
      replayInfo.setText(
          QString("Tempo de processo: %1 s (%2 min) / %3 min    •    %4")
              .arg(curS, 0, 'f', 0)
              .arg(curS / 60.0, 0, 'f', 2)
              .arg(totalDur / 60.0, 0, 'f', 1)
              .arg(stateTxt));
    };

    QTimer timer;
    double cursor = 0.0;
    bool paused = false;
    updateReplayInfo(0.0);

    connect(&pauseBtn, &QPushButton::clicked, &d, [&] {
      paused = !paused;
      pauseBtn.setText(paused ? "Retomar" : "Pausar");
    });
    connect(&restartBtn, &QPushButton::clicked, &d, [&] {
      cursor = 0.0;
      paused = false;
      pauseBtn.setText("Pausar");
      chart.data.clear();
      chart.lot = hasDynamicState ? Obj{} : staticLot;
      updateReplayInfo(0.0);
      chart.update();
      if (!timer.isActive())
        timer.start(50);
    });
    connect(&timer, &QTimer::timeout, &d, [&] {
      if (paused)
        return;
      double mult = speed.currentData().toDouble();
      if (mult <= 0.0)
        mult = autoSpeed;
      cursor += 0.05 * mult;
      while (chart.data.size() < rows.size() &&
             rows[chart.data.size()][0].toDouble() <= cursor) {
        chart.data.append(rows[chart.data.size()]);
      }
      if (!chart.data.isEmpty()) {
        if (hasDynamicState)
          chart.lot = frameLots[chart.data.size() - 1];
        updateReplayInfo(chart.data.back()[0].toDouble());
      }
      chart.update();
      if (chart.data.size() == rows.size())
        timer.stop();
    });
    timer.start(50);
    d.exec();
  }

  void edit() {
    if (key.text().isEmpty()) {
      QMessageBox::information(
          this, "Credencial necessária",
          "Informe a credencial administrativa na aba Administração antes de "
          "criar ou editar uma receita.");
      return;
    }
    QDialog d(this);
    d.setWindowTitle("Criar ou editar receita");
    QFormLayout f(&d);
    QLineEdit name(recipes.currentText());
    f.addRow("Receita", &name);
    Obj old = catalog[name.text()].toObject();
    QDoubleSpinBox temp, ren, tol, cov, hit;
    auto field = [&](QString label, QDoubleSpinBox &s, QString k, double value,
                     double max) {
      s.setDecimals(3);
      s.setRange(.001, max);
      s.setValue(old[k].toDouble(value));
      f.addRow(label, &s);
    };
    field("Temperatura (°C)", temp, "temperature", 35, 100);
    field("Coalho (mL/L)", ren, "rennet", .04, 100);
    field("Tolerância bilateral (s)", tol, "tol", 60, 600);
    field("Cobertura mínima (0–1)", cov, "coverage", 1, 1);
    field("Fração dentro da tolerância", hit, "within", .8, 1);
    QDialogButtonBox buttons(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    f.addRow(&buttons);
    connect(&buttons, &QDialogButtonBox::accepted, &d, &QDialog::accept);
    connect(&buttons, &QDialogButtonBox::rejected, &d, &QDialog::reject);
    if (d.exec())
      send({{"op", "recipe"},
            {"recipe", name.text()},
            {"temperature", temp.value()},
            {"rennet", ren.value()},
            {"tol", tol.value()},
            {"coverage", cov.value()},
            {"within", hit.value()}});
  }

public:
  ~Window() override { stopLocalStation(); }

  Window() {
    addr.setText("ws://127.0.0.1:8080/ws");
    setWindowTitle("Ponto de corte");
    resize(1280, 860);
    setMinimumSize(980, 720);
    setFont(QFont("Inter", 10));
    setStyleSheet(R"(
      QWidget { background: #f4f5ef; color: #172723; }
      QLabel#eyebrow { color: #82918a; font-size: 10px; font-weight: 700; letter-spacing: 1px; }
      QLabel#title { color: #172723; font-size: 25px; font-weight: 700; }
      QLabel#subtitle { color: #68766f; font-size: 12px; }
      QLabel#status { background: #e8ede7; color: #40584c; border: 1px solid #d9e1d7; border-radius: 14px; padding: 7px 13px; font-weight: 600; }
      QLabel#status[connected="true"] { background: #e4f1e8; color: #24714a; border-color: #cee5d6; }
      QLabel#status[alarm="true"] { background: #fff0da; color: #9b591a; border-color: #f2d6aa; }
      QLabel#diagnostic { color: #697871; padding: 10px; background: #edf0e9; border-radius: 10px; }
      QFrame#surface { background: #ffffff; border: 1px solid #e4e8e0; border-radius: 16px; }
      QTabWidget::pane { border: 1px solid #e3e8e0; background: #ffffff; border-radius: 14px; top: -1px; }
      QTabBar::tab { background: transparent; color: #718078; padding: 12px 20px; margin-right: 4px; border-bottom: 2px solid transparent; font-weight: 600; }
      QTabBar::tab:selected { color: #287759; border-bottom-color: #398b68; }
      QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #ffffff; border: 1px solid #dce3dc; border-radius: 9px; padding: 9px 11px; selection-background-color: #6aab83; }
      QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #64a783; }
      QPushButton { background: #edf2ec; color: #2b5140; border: 1px solid #e0e8df; border-radius: 9px; padding: 10px 15px; font-weight: 600; }
      QPushButton:hover { background: #e2eee5; border-color: #bdd8c4; }
      QPushButton:pressed { background: #d4e6d9; }
      QPushButton#primary { background: #287759; color: white; border-color: #287759; }
      QPushButton#primary:hover { background: #21664c; }
      QPushButton#danger { color: #a34e42; background: #fff5f2; border-color: #f0ddd6; }
      QCheckBox { spacing: 8px; font-weight: 600; color: #2b5140; }
      QTextEdit { background: #fbfcf9; border: 1px solid #e4e8e0; border-radius: 12px; padding: 12px; color: #41544a; }
      QScrollBar:vertical { background: transparent; width: 9px; margin: 3px; }
      QScrollBar::handle:vertical { background: #cbd6cc; border-radius: 4px; min-height: 24px; }
    )");

    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(30, 24, 30, 26);
    outer->setSpacing(18);

    auto *top = new QHBoxLayout;
    outer->addLayout(top);
    auto *brand = new QVBoxLayout;
    auto *title = new QLabel("Ponto de corte");
    title->setObjectName("title");
    auto *subtitle = new QLabel("Monitoramento óptico da coalhada");
    subtitle->setObjectName("subtitle");
    brand->addWidget(title);
    brand->addWidget(subtitle);
    top->addLayout(brand);
    top->addStretch();
    top->addWidget(&addr);
    addr.setPlaceholderText("ws://192.168.4.1/ws");
    addr.setMinimumWidth(220);
    top->addWidget(&link);
    link.setObjectName("primary");
    top->addWidget(&status);
    status.setObjectName("status");
    status.setText("Desconectado");
    key.setText("bancada");

    auto *tabs = new QTabWidget;
    auto *navigation = new fluent::navigation::Pivot;
    navigation->addItem("Produção e coleta");
    navigation->addItem("Gerenciamento");
    navigation->addItem("Administração");
    connect(navigation, &fluent::navigation::Pivot::currentChanged, tabs,
            &QTabWidget::setCurrentIndex);
    tabs->tabBar()->hide();
    outer->addWidget(navigation);
    outer->addWidget(tabs);

    auto page = [&](QString label) {
      auto *w = new QWidget;
      tabs->addTab(w, label);
      auto *layout = new QVBoxLayout(w);
      layout->setContentsMargins(18, 20, 18, 18);
      layout->setSpacing(14);
      return layout;
    };
    auto *p = page("Produção e coleta");
    auto *m = page("Gerenciamento");
    auto *a = page("Administração");

    auto button = [&](QBoxLayout *layout, QString text,
                      std::function<void()> fn) -> QPushButton * {
      auto *b = new fluent::basicinput::Button(text);
      if (text == "Iniciar produção" || text == "Calibrar receita selecionada")
        b->setFluentStyle(fluent::basicinput::Button::Accent);
      layout->addWidget(b);
      connect(b, &QPushButton::clicked, this, fn);
      return b;
    };
    auto row = [&](QVBoxLayout *l) {
      auto *h = new QHBoxLayout;
      l->addLayout(h);
      return h;
    };

    // --- Aba 1: Produção e coleta ---
    auto *r = row(p);
    auto *recipeLabel = new QLabel("RECEITA");
    recipeLabel->setObjectName("eyebrow");
    r->addWidget(recipeLabel);
    r->addWidget(&recipes);
    recipes.setMinimumWidth(180);
    r->addStretch();
    duration.setRange(1, 1440);
    duration.setValue(60);
    duration.setSuffix(" min");
    r->addWidget(&duration);
    for (bool production : {false, true}) {
      auto *btn = button(r, production ? "Iniciar produção" : "Iniciar coleta", [=] {
        send({{"op", "start"},
              {"recipe", recipes.currentText()},
              {"production", production},
              {"duration", 60 * duration.value()}});
      });
      if (production)
        btn->setObjectName("primary");
    }
    button(r, "Encerrar", [&] { send({{"op", "stop"}, {"lot", running}}); });

    p->addWidget(&info);
    info.setStyleSheet("background:#edf3ed;border-radius:10px;padding:12px;"
                       "color:#345242;font-weight:600;");
    p->addWidget(&plot, 1);

    connect(&lots, &QComboBox::currentTextChanged, this,
            [this](const QString &lot) {
              if (lot == shown)
                return;
              shown = lot;
              plot.data.clear();
              plot.lot = history[shown].toObject();
              plot.update();
              read();
            });

    p->addWidget(makePlotLegend());

    auto *h = row(p);
    h->addWidget(&lots);
    button(h, "Marcar corte agora",
           [&] { send({{"op", "mark"}, {"lot", running}}); });
    plot.mark = [&](double s) {
      if (QMessageBox::question(this, "Anotar corte",
                                QString("Registrar corte em %1 s (%2 min)?")
                                    .arg(s, 0, 'f', 1)
                                    .arg(s / 60.0, 0, 'f', 2)) ==
          QMessageBox::Yes)
        send({{"op", "mark"}, {"lot", shown}, {"s", s}});
    };
    button(h, "Exportar CSV", [&] {
      if (plot.data.isEmpty() || plot.data.size() < plot.lot["count"].toInt())
        return;
      QFile f(QFileDialog::getSaveFileName(this, "Exportar", shown + ".csv"));
      if (!f.open(QIODevice::WriteOnly))
        return;
      QTextStream out(&f);
      out << "time_s,red,green,blue\n";
      for (auto v : plot.data)
        out << v[0].toDouble() << ',' << v[1].toDouble() << ','
            << v[2].toDouble() << ',' << v[3].toDouble() << '\n';
      QFile meta(f.fileName() + ".json");
      if (meta.open(QIODevice::WriteOnly))
        meta.write(QJsonDocument(plot.lot).toJson());
    });

    // --- Aba 2: Gerenciamento ---
    auto *manageLabel = new QLabel("Receita selecionada");
    m->addWidget(manageLabel);
    m->addWidget(&managementRecipes);
    connect(&managementRecipes, &QComboBox::currentTextChanged, this,
            [this](const QString &name) { recipes.setCurrentText(name); });
    connect(&recipes, &QComboBox::currentTextChanged, this,
            [this](const QString &name) {
              managementRecipes.setCurrentText(name);
              if (ws.state() == QAbstractSocket::ConnectedState)
                refresh();
            });

    auto *manageActions = row(m);
    button(manageActions, "Reproduzir CSV / Log", [&] { replayCsv(); });
    button(manageActions, "Importar pasta de receita", [&] {
      if (key.text().isEmpty()) {
        QMessageBox::information(
            this, "Credencial necessária",
            "Informe a credencial administrativa na aba Administração antes de "
            "importar uma pasta.");
        return;
      }
      QString dir = QFileDialog::getExistingDirectory(
          this, "Selecionar pasta de receita (Evangelion)", findRepoRoot());
      if (!dir.isEmpty())
        send({{"op", "import_folder"}, {"path", dir}});
    });
    button(manageActions, "Criar ou editar receita", [&] { edit(); });

    // Parâmetros de calibração Evangelion (Router Padrão / Genético)
    auto *calOpts = row(m);
    calOpts->addWidget(new QLabel("Modo:"));
    objectiveMode.addItems({"precisao", "seguro"});
    calOpts->addWidget(&objectiveMode);
    calOpts->addSpacing(10);
    calOpts->addWidget(&useGenetic);
    calOpts->addWidget(new QLabel("Pop:"));
    gaPop.setRange(8, 500);
    gaPop.setValue(48);
    calOpts->addWidget(&gaPop);
    calOpts->addWidget(new QLabel("Ger:"));
    gaGenerations.setRange(2, 300);
    gaGenerations.setValue(25);
    calOpts->addWidget(&gaGenerations);
    calOpts->addWidget(new QLabel("Teto:"));
    gaMaxMinutes.setRange(1, 120);
    gaMaxMinutes.setValue(10);
    gaMaxMinutes.setSuffix(" min");
    calOpts->addWidget(&gaMaxMinutes);
    calOpts->addStretch();

    auto updateGaFields = [this](bool enabled) {
      gaPop.setEnabled(enabled);
      gaGenerations.setEnabled(enabled);
      gaMaxMinutes.setEnabled(enabled);
    };
    updateGaFields(false);
    connect(&useGenetic, &QCheckBox::toggled, this, updateGaFields);

    calibrateButton = button(m, "Calibrar receita selecionada", [&] {
      if (recipes.currentText().isEmpty()) {
        QMessageBox::information(
            this, "Selecione uma receita",
            "Crie, importe ou selecione uma receita antes de calibrar.");
        return;
      }
      if (key.text().isEmpty()) {
        QMessageBox::information(this, "Credencial necessária",
                                 "Informe a credencial administrativa na aba "
                                 "Administração antes de calibrar.");
        return;
      }
      send({{"op", "calibrate"},
            {"recipe", recipes.currentText()},
            {"objective_mode", objectiveMode.currentText()},
            {"use_genetic", useGenetic.isChecked()},
            {"ga_pop", gaPop.value()},
            {"ga_generations", gaGenerations.value()},
            {"ga_max_minutes", double(gaMaxMinutes.value())},
            {"ga_seed", 42}});
    });
    calibrateButton->setObjectName("primary");

    report.setReadOnly(true);
    report.setMinimumHeight(250);
    m->addWidget(&report, 1);

    // --- Aba 3: Administração ---
    a->addWidget(new QLabel("Credencial administrativa da estação"));
    key.setEchoMode(QLineEdit::Password);
    key.setPlaceholderText("Credencial da estação");
    a->addWidget(&key);
    key.setToolTip("Necessária para criar receitas, importar pastas, calibrar, "
                   "liberar modelos e alterar a estação.");
    button(a, "Liberar ou restaurar versão", [&] {
      if (key.text().isEmpty()) {
        QMessageBox::information(
            this, "Credencial necessária",
            "Informe a credencial administrativa antes de liberar uma versão.");
        return;
      }
      bool ok;
      int v = QInputDialog::getInt(this, "Modelo", recipes.currentText(), 1, 1,
                                   10000, 1, &ok);
      if (ok)
        send({{"op", "release"},
              {"recipe", recipes.currentText()},
              {"version", v}});
    });
    button(a, "Exportar versões e validações", [&] {
      QFile f(QFileDialog::getSaveFileName(this, "Modelos", "modelos.json"));
      if (f.open(QIODevice::WriteOnly))
        f.write(QJsonDocument(catalog).toJson());
    });
    button(a, "Configurar intervalo de aquisição", [&] {
      if (key.text().isEmpty()) {
        QMessageBox::information(
            this, "Credencial necessária",
            "Informe a credencial administrativa antes de alterar o intervalo.");
        return;
      }
      bool ok;
      int interval = QInputDialog::getInt(
          this, "Sensor", "Intervalo entre amostras (s)", 1, 1, 10, 1, &ok);
      if (ok)
        send({{"op", "configure"}, {"period_s", interval}});
    });
    button(a, "Arquivar receita selecionada", [&] {
      if (key.text().isEmpty()) {
        QMessageBox::information(
            this, "Credencial necessária",
            "Informe a credencial administrativa antes de arquivar uma receita.");
        return;
      }
      if (QMessageBox::question(this, "Arquivar", recipes.currentText()) ==
          QMessageBox::Yes)
        send({{"op", "archive"}, {"recipe", recipes.currentText()}});
    });
    a->addWidget(&diagnostic);
    a->addStretch();

    // --- Conexão com estação local Python (ou ESP32) ---
    connect(&link, &QPushButton::clicked, [&] {
      connecting = !connecting;
      if (connecting) {
        QUrl url(addr.text().trimmed());
        bool isLocal = (url.host() == "127.0.0.1" || url.host() == "localhost");
        quint16 port = url.port(8080);
        if (isLocal && !isLocalPortOpen("127.0.0.1", port)) {
          QString repoRoot = findRepoRoot();
          if (repoRoot.isEmpty()) {
            connecting = false;
            QMessageBox::critical(
                this, "Estação Evangelion",
                "Não foi possível localizar run_station.py. Inicie a estação "
                "manualmente com: python run_station.py");
            return;
          }
          QString dataDir = repoRoot + "/station_data";
          QString inputDir = repoRoot + "/input";
          QString outputDir = repoRoot + "/output";
          QDir().mkpath(dataDir);
          QString pythonBin = qEnvironmentVariable("EVANGELION_PYTHON");
          if (pythonBin.isEmpty()) {
#ifdef Q_OS_WIN
            pythonBin = "python";
#else
            pythonBin = "python3";
#endif
          }
          stationProcess.setWorkingDirectory(repoRoot);
          stationProcess.setProgram(pythonBin);
          stationProcess.setArguments(
              {repoRoot + "/run_station.py", "--host", "127.0.0.1", "--port",
               QString::number(port), "--data-dir", dataDir, "--input-dir",
               inputDir, "--output-dir", outputDir, "--key",
               key.text().isEmpty() ? "bancada" : key.text(), "--speed", "1"});
          stationProcess.start();
          if (!stationProcess.waitForStarted(2000)) {
            connecting = false;
            QMessageBox::critical(
                this, "Estação local",
                "Não foi possível iniciar a estação Python (run_station.py). "
                "Verifique se o Python e as dependências do Evangelion estão "
                "instalados.");
            return;
          }
          spawnedLocalStation = true;
          status.setText("Iniciando estação Evangelion...");
          // Aguarda brevemente o servidor Python abrir a porta WebSocket
          for (int attempt = 0; attempt < 25; ++attempt) {
            if (isLocalPortOpen("127.0.0.1", port))
              break;
            QCoreApplication::processEvents();
            QTimer waitTimer;
            waitTimer.setSingleShot(true);
            QEventLoop loop;
            connect(&waitTimer, &QTimer::timeout, &loop, &QEventLoop::quit);
            waitTimer.start(150);
            loop.exec();
          }
          if (key.text().isEmpty())
            key.setText("bancada");
        }
        shown.clear();
        plot.data.clear();
        ws.open(url);
      } else {
        ws.close();
        stopLocalStation();
      }
      link.setText(connecting ? "Desconectar estação"
                              : "Iniciar estação local");
    });

    connect(&ws, &QWebSocket::connected, [&] {
      status.setText("Conectado");
      updateStatusStyle(true, false);
      pending = false;
      refresh();
    });
    connect(&ws, &QWebSocket::disconnected, [&] {
      if (!running.isEmpty() && disconnectedLot.isEmpty()) {
        disconnectedLot = running;
        lastAlarm = history[running].toObject()["alarm"].toDouble(-1);
      }
      status.setText(connecting ? "Fluxo interrompido" : "Desconectado");
      updateStatusStyle(false, false);
      pending = false;
    });
    connect(&stationProcess, &QProcess::errorOccurred, this,
            [this](QProcess::ProcessError) {
              status.setText("Estação local Python indisponível");
            });
    connect(&ws, &QWebSocket::textMessageReceived, this, &Window::receive);
    connect(&poll, &QTimer::timeout, [&] {
      if (!connecting)
        return;
      if (ws.state() == QAbstractSocket::UnconnectedState)
        ws.open(QUrl(addr.text().trimmed()));
      else if (ws.state() == QAbstractSocket::ConnectedState)
        refresh();
    });
    poll.start(1000);
  }
};

int main(int argc, char **argv) {
  QApplication app(argc, argv);
  Window w;
  w.show();
  return app.exec();
}
