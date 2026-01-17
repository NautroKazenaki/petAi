import { Injectable, InternalServerErrorException } from '@nestjs/common';
import { HttpService } from '@nestjs/axios';
import { firstValueFrom } from 'rxjs';
import FormData from 'form-data';

@Injectable()
export class MlService {
  private readonly mlServiceUrl: string;

  constructor(private readonly httpService: HttpService) {
    this.mlServiceUrl = process.env.ML_SERVICE_URL || 'http://localhost:8000';
  }

  async checkHealth() {
    try {
      const response = await firstValueFrom(
        this.httpService.get(`${this.mlServiceUrl}/health`),
      );
      return response.data;
    } catch (error) {
      throw new InternalServerErrorException('ML service is not responding');
    }
  }

  async getModelInfo() {
    try {
      const response = await firstValueFrom(
        this.httpService.get(`${this.mlServiceUrl}/model/info`),
      );
      return response.data;
    } catch (error) {
      throw new InternalServerErrorException('Failed to get model info');
    }
  }

  async detectLicensePlate(file: Express.Multer.File) {
    try {
      const formData = new FormData();
      formData.append('file', file.buffer, {
        filename: file.originalname,
        contentType: file.mimetype,
      });

      const response = await firstValueFrom(
        this.httpService.post(`${this.mlServiceUrl}/detect`, formData, {
          headers: {
            ...formData.getHeaders(),
          },
        }),
      );

      return {
        success: true,
        filename: file.originalname,
        fileSize: file.size,
        mimeType: file.mimetype,
        ...response.data,
      };
    } catch (error) {
      console.error('ML service error:', error.response?.data || error.message);
      throw new InternalServerErrorException(
        error.response?.data?.detail || 'Detection failed',
      );
    }
  }
}
