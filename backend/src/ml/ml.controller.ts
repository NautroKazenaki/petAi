import {
  Controller,
  Post,
  UploadedFile,
  UseInterceptors,
  Get,
  BadRequestException,
  InternalServerErrorException,
} from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import { MlService } from './ml.service';
import { Express } from 'express';

@Controller('ml')
export class MlController {
  constructor(private readonly mlService: MlService) {}

  @Get('health')
  async checkMlServiceHealth() {
    try {
      return await this.mlService.checkHealth();
    } catch (error) {
      throw new InternalServerErrorException('ML service is not available');
    }
  }

  @Get('model-info')
  async getModelInfo() {
    try {
      return await this.mlService.getModelInfo();
    } catch (error) {
      throw new InternalServerErrorException('Failed to get model info');
    }
  }

  @Post('detect')
  @UseInterceptors(FileInterceptor('file'))
  async detectLicensePlate(
    @UploadedFile() file: Express.Multer.File,
  ) {
    if (!file) {
      throw new BadRequestException('No file uploaded');
    }

    // Validate file type
    const allowedMimeTypes = ['image/jpeg', 'image/png', 'image/jpg', 'image/webp'];
    if (!allowedMimeTypes.includes(file.mimetype)) {
      throw new BadRequestException(
        `Invalid file type. Allowed types: ${allowedMimeTypes.join(', ')}`,
      );
    }

    // Validate file size (max 10MB)
    const maxSize = 10 * 1024 * 1024;
    if (file.size > maxSize) {
      throw new BadRequestException('File too large. Maximum size is 10MB');
    }

    try {
      const result = await this.mlService.detectLicensePlate(file);
      return result;
    } catch (error) {
      console.error('Detection error:', error);
      throw new InternalServerErrorException(
        `Detection failed: ${error.message}`,
      );
    }
  }
}
