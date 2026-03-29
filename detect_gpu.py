import torch


def main():
    try:
        print("PyTorch:", torch.__version__)
    except Exception as e:
        print("PyTorch not available:", e)
        return

    cuda_avail = torch.cuda.is_available()
    print("CUDA disponibile:", cuda_avail)
    if cuda_avail:
        try:
            print("GPU:", torch.cuda.get_device_name(0))
            prop = torch.cuda.get_device_properties(0)
            print(f"VRAM: {prop.total_memory / 1e9:.1f} GB")
        except Exception as e:
            print("Errore ottenimento info GPU:", e)


if __name__ == "__main__":
    main()
