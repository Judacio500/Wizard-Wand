#pragma once
#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <atomic>

static BLEServer* wandServer = nullptr;
static BLECharacteristic* wandCharacteristic = nullptr;
static BLE2902* wandCCCD = nullptr;
static std::atomic<bool> bleConnected(false);
static std::atomic<bool> restartAdvertising(false);

class WandCallbacks : public BLEServerCallbacks {
public:
    void onConnect(BLEServer* server) override {
        bleConnected.store(true);
    }
    void onDisconnect(BLEServer* server) override {
        bleConnected.store(false);
        if (wandCCCD) wandCCCD->setNotifications(false);
        restartAdvertising.store(true);
    }
};

inline void inicializarBLE() {
    BLEDevice::init("WizardWand_S3");
    wandServer = BLEDevice::createServer();
    wandServer->setCallbacks(new WandCallbacks());
    BLEService* service = wandServer->createService("0000ffe0-0000-1000-8000-00805f9b34fb");
    wandCharacteristic = service->createCharacteristic(
        "0000ffe1-0000-1000-8000-00805f9b34fb", BLECharacteristic::PROPERTY_NOTIFY
    );
    wandCCCD = new BLE2902();
    wandCharacteristic->addDescriptor(wandCCCD);
    service->start();
    BLEAdvertising* advertising = BLEDevice::getAdvertising();
    advertising->addServiceUUID(service->getUUID());
    advertising->setScanResponse(true);
    BLEDevice::startAdvertising();
}

inline void atenderBLE() {
    if (restartAdvertising.exchange(false) && !bleConnected.load()) {
        BLEDevice::startAdvertising();
    }
}

inline bool enviarBLE(uint8_t codigo) {
    if (!bleConnected.load()) return false;
    if (!wandCharacteristic || !wandCCCD) return false;
    if (!wandCCCD->getNotifications()) return false;
    wandCharacteristic->setValue(&codigo, 1);
    wandCharacteristic->notify();
    return true;
}
